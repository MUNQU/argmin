// Copyright 2018-2024 argmin developers
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// http://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! # Particle Swarm Optimization (PSO)
//!
//! Particle Swarm Optimization is a population-based metaheuristic that simulates the social
//! behavior of bird flocking or fish schooling. Each particle in the swarm represents a potential
//! solution and moves through the search space influenced by its own best position and the best
//! position found by the swarm.
//!
//! This implementation provides the canonical PSO algorithm as described in \[0\], along with
//! several optional enhancements including time-varying coefficients, chaotic inertia, multiple
//! initialization strategies, mutation operators, and velocity control mechanisms.
//!
//! A run stops at its maximum number of iterations or a target cost, or, when a stop rule is
//! set, when the swarm has converged: the best cost stopped improving, or the swarm gathered
//! around the best position \[1\]. A run that stops by a rule ends with `SolverConverged`.
//!
//! For details see [`ParticleSwarm`].
//!
//! ## References
//!
//! \[0\] Zambrano-Bigiarini, M. et.al. (2013): Standard Particle Swarm Optimisation 2011 at
//! CEC-2013: A baseline for future PSO improvements. 2013 IEEE Congress on Evolutionary
//! Computation. <https://doi.org/10.1109/CEC.2013.6557848>
//!
//! \[1\] Zielinski, K., & Laur, R. (2007). Stopping criteria for a constrained single-objective
//! particle swarm optimization algorithm. Informatica, 31(1), 51-59.

use crate::core::{
    ArgminFloat, CostFunction, Error, PopulationState, Problem, Solver, State, SyncAlias,
    TerminationReason, TerminationStatus, KV,
};
use argmin_math::{
    ArgminAdd, ArgminL2Norm, ArgminMinMax, ArgminMul, ArgminRandom, ArgminSignum, ArgminSub,
    ArgminZeroLike,
};
#[cfg(feature = "rand")]
use rand::Rng;
use rand::RngExt;
#[cfg(feature = "rand")]
use rand_distr::{Cauchy, Distribution, Normal};
#[cfg(feature = "serde1")]
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Strategy for initializing particle positions
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub enum InitializationStrategy {
    /// Standard uniform random initialization (default)
    #[default]
    UniformRandom,
    /// Latin Hypercube Sampling: each coordinate is divided into as many equal intervals as
    /// there are particles, every interval holds one particle, and the intervals of the
    /// coordinates are matched by independent random permutations
    LatinHypercube,
    /// Opposition-Based Learning - generates both random and opposite positions, selects best
    OppositionBased,
}

/// Mutation strategy for avoiding local optima
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub enum MutationStrategy {
    /// No mutation
    #[default]
    None,
    /// Gaussian mutation with specified standard deviation
    Gaussian(f64),
    /// Cauchy mutation with specified scale parameter
    Cauchy(f64),
}

/// Determines which particles to apply mutation to
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub enum MutationApplication {
    /// No mutation application (default)
    #[default]
    None,
    /// Apply mutation only to the global best particle (most efficient)
    GlobalBestOnly,
    /// Apply mutation to all particles with given probability (maximum diversity)
    AllParticles,
    /// Apply mutation only to particles with below-average fitness (balanced approach)
    BelowAverage,
}

/// Strategy for controlling acceleration coefficients (cognitive and social factors)
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub enum AccelerationCoefficientStrategy<F> {
    /// Constant coefficients throughout optimization (canonical PSO)
    Constant {
        /// Cognitive coefficient (c1)
        cognitive: F,
        /// Social coefficient (c2)
        social: F,
    },
    /// Time-Varying Acceleration Coefficients (TVAC)
    TimeVarying {
        /// Initial cognitive factor
        c1_initial: F,
        /// Final cognitive factor
        c1_final: F,
        /// Initial social factor
        c2_initial: F,
        /// Final social factor
        c2_final: F,
    },
}

impl<F: ArgminFloat> Default for AccelerationCoefficientStrategy<F> {
    fn default() -> Self {
        // Canonical PSO default values
        AccelerationCoefficientStrategy::Constant {
            cognitive: float!(0.5 + 2.0f64.ln()),
            social: float!(0.5 + 2.0f64.ln()),
        }
    }
}

/// Strategy for controlling inertia weight
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub enum InertiaWeightStrategy<F> {
    /// Constant inertia weight (canonical PSO)
    Constant(F),
    /// Chaotic inertia weight using logistic map
    Chaotic {
        /// Minimum inertia weight
        w_min: F,
        /// Maximum inertia weight
        w_max: F,
        /// Current chaotic state (z in (0,1) for logistic map)
        state: F,
    },
}

impl<F: ArgminFloat> Default for InertiaWeightStrategy<F> {
    fn default() -> Self {
        // Canonical PSO default value
        InertiaWeightStrategy::Constant(float!(1.0f64 / (2.0 * 2.0f64.ln())))
    }
}

/// Settings of the improvement stop rule, see
/// [`with_improvement_stop`](`ParticleSwarm::with_improvement_stop`)
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
struct ImprovementStop<F> {
    /// Number of iterations over which the best cost is compared
    window: u64,
    /// Absolute tolerance on the improvement
    tol_abs: F,
    /// Tolerance on the improvement relative to the best cost
    tol_rel: F,
}

/// # Particle Swarm Optimization (PSO)
///
/// Canonical implementation of the particle swarm optimization method as outlined in \[0\], along
/// with several optional enhancements including time-varying coefficients, chaotic inertia,
/// multiple initialization strategies, mutation operators, and velocity control mechanisms.
///
/// The `rayon` feature enables parallel computation of the cost function, which can be beneficial
/// for expensive cost functions but may reduce performance for cheap ones. Benchmark both modes
/// to determine the best configuration for your problem.
///
/// ## Configuration
///
/// The solver is configured using builder methods. The canonical PSO uses constant inertia weight
/// and constant acceleration coefficients, with uniform random initialization. Several optional
/// enhancements are available:
///
/// ### Inertia Weight
///
/// The inertia weight controls particle momentum (defaults to `1/(2 * ln(2))`). It can be set
/// to a constant value via [`with_inertia_factor`](`ParticleSwarm::with_inertia_factor`), or
/// configured to vary chaotically via [`with_chaotic_inertia`](`ParticleSwarm::with_chaotic_inertia`)
/// using a logistic map \[6\].
///
/// ### Acceleration Coefficients
///
/// The cognitive (c1) and social (c2) coefficients control learning from personal and swarm
/// experience (both default to `0.5 + ln(2)`). They can be set to constant values via
/// [`with_cognitive_factor`](`ParticleSwarm::with_cognitive_factor`) and
/// [`with_social_factor`](`ParticleSwarm::with_social_factor`), or configured to vary linearly
/// over iterations via [`with_tvac`](`ParticleSwarm::with_tvac`) (time-varying acceleration
/// coefficients) \[3\].
///
/// ### Initialization Strategy
///
/// The initial particle positions can be configured via
/// [`with_initialization_strategy`](`ParticleSwarm::with_initialization_strategy`) with three
/// options: `UniformRandom` (default), `LatinHypercube` for stratified sampling \[7, 8\], or
/// `OppositionBased` to evaluate both random and opposite positions \[4, 5\].
///
/// ### Mutation
///
/// Mutation helps escape local optima and can be configured via
/// [`with_mutation`](`ParticleSwarm::with_mutation`) \[9, 10\]. Strategies include `None`
/// (default), `Gaussian`, or `Cauchy` distributions. The distribution gives the length of the
/// step, as a fraction of the size of the search box, and its direction is drawn at random:
/// the step of coordinate `k` is `length * u_k * (max_k - min_k)`, with `u_k` uniform on
/// `[-1, 1]`. The mutation can be applied to `GlobalBestOnly`, `AllParticles`, or
/// `BelowAverage` particles.
///
/// ### Velocity Control
///
/// Two velocity control mechanisms are available: [`with_velocity_clamping`](`ParticleSwarm::with_velocity_clamping`)
/// limits velocity magnitude to prevent divergence \[2\], and
/// [`with_velocity_mutation`](`ParticleSwarm::with_velocity_mutation`) reinitializes near-zero
/// velocity components to prevent stagnation \[3\].
///
/// ### Stop Rules
///
/// By default a run stops only at its maximum number of iterations or a target cost, and ends
/// with `MaxItersReached` or `TargetCostReached`. Two stop rules, both off by default, stop it
/// with `SolverConverged` when the swarm has converged:
/// [`with_improvement_stop`](`ParticleSwarm::with_improvement_stop`) when the best cost improved
/// by at most a tolerance over a window of iterations, and
/// [`with_radius_stop`](`ParticleSwarm::with_radius_stop`) when every particle is close to the
/// best position, relative to the size of the search box \[11\]. The rules draw no random
/// numbers, so a run with the same seed is the same as without them up to the iteration where
/// it stops.
///
/// ### NaN Costs
///
/// A NaN cost counts as `+∞`, the worst cost: the swarm stores it as `+∞` when it evaluates a
/// particle or a mutation, and when it receives a population. A run where some costs are NaN
/// keeps the best of the other particles, and a run where every cost is NaN reports a best cost
/// of `+∞`.
///
/// ## Requirements on the optimization problem
///
/// The optimization problem is required to implement [`CostFunction`].
///
/// ## References
///
/// \[0\] Zambrano-Bigiarini, M. et.al. (2013): Standard Particle Swarm Optimisation 2011 at
/// CEC-2013: A baseline for future PSO improvements. 2013 IEEE Congress on Evolutionary
/// Computation. <https://doi.org/10.1109/CEC.2013.6557848>
///
/// \[1\] <https://en.wikipedia.org/wiki/Particle_swarm_optimization>
///
/// \[2\] Shi, Y., & Eberhart, R. C. (1998). A modified particle swarm optimizer. In Proceedings
/// of the 1998 IEEE International Conference on Evolutionary Computation, IEEE World Congress on
/// Computational Intelligence (pp. 69-73). Anchorage, AK, USA.
/// <https://doi.org/10.1109/ICEC.1998.699146>
///
/// \[3\] Ratnaweera, A., Halgamuge, S. K., & Watson, H. C. (2004). Self-organizing hierarchical
/// particle swarm optimizer with time-varying acceleration coefficients. IEEE Transactions on
/// Evolutionary Computation, 8(3), 240-255. <https://doi.org/10.1109/TEVC.2004.826071>
///
/// \[4\] Tizhoosh, H. R. (2005). Opposition-Based Learning: A New Scheme for Machine
/// Intelligence. In Proceedings of International Conference on Computational Intelligence for
/// Modelling Control and Automation (CIMCA 2005) (Vol. I, pp. 695-701). Vienna, Austria.
/// <https://doi.org/10.1109/CIMCA.2005.1631345>
///
/// \[5\] Wang, H., Wu, Z., Rahnamayan, S., Liu, Y., & Ventresca, M. (2011). Enhancing particle
/// swarm optimization using generalized opposition-based learning. Information Sciences, 181(20),
/// 4699-4714. <https://doi.org/10.1016/j.ins.2011.03.016>
///
/// \[6\] Liu, B., Wang, L., Jin, Y. H., Tang, F., & Huang, D. X. (2005). Improved particle swarm
/// optimization combined with chaos. Chaos, Solitons & Fractals, 25(5), 1261-1271.
/// <https://doi.org/10.1016/j.chaos.2004.11.095>
///
/// \[7\] Jakubcová, M., Máca, P., & Pech, P. (2014). A Comparison of Selected Modifications
/// of the Particle Swarm Optimization Algorithm. Journal of Applied Mathematics, 2014, 293087.
/// <https://doi.org/10.1155/2014/293087>
///
/// \[8\] Kazimipour, B., Li, X., & Qin, A. K. (2014). A review of population initialization
/// techniques for evolutionary algorithms. In 2014 IEEE Congress on Evolutionary Computation
/// (CEC) (pp. 2585-2592). <https://doi.org/10.1109/CEC.2014.6900618>
///
/// \[9\] Stacey, A., Jancic, M., & Grundy, I. (2003). Particle swarm optimization with mutation.
/// In Proceedings of the 2003 Congress on Evolutionary Computation (CEC 2003) (Vol. 2, pp.
/// 1425-1430). Canberra, Australia. <https://doi.org/10.1109/CEC.2003.1299838>
///
/// \[10\] Yao, X., Liu, Y., & Lin, G. (1999). Evolutionary programming made faster. IEEE
/// Transactions on Evolutionary Computation, 3(2), 82-102. <https://doi.org/10.1109/4235.771163>
///
/// \[11\] Zielinski, K., & Laur, R. (2007). Stopping criteria for a constrained single-objective
/// particle swarm optimization algorithm. Informatica, 31(1), 51-59.
#[derive(Clone)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub struct ParticleSwarm<P, F, R> {
    // Core PSO parameters
    /// Bounds on parameter space
    bounds: (P, P),
    /// Number of particles
    num_particles: usize,

    // PSO strategy parameters
    /// Inertia weight strategy
    inertia_strategy: InertiaWeightStrategy<F>,
    /// Acceleration coefficient strategy
    acceleration_strategy: AccelerationCoefficientStrategy<F>,

    // Population initialization
    /// Particle initialization strategy
    initialization_strategy: InitializationStrategy,

    // Velocity control
    /// Velocity clamping factor (as fraction of search space range, None = disabled)
    velocity_clamp_factor: Option<F>,
    /// Threshold below which velocity is considered near-zero and should be reinitialized (None = disabled)
    velocity_mutation_threshold: Option<F>,

    // Mutation parameters
    /// Mutation strategy
    mutation_strategy: MutationStrategy,
    /// Mutation probability (applied per iteration)
    mutation_probability: F,
    /// Which particles to apply mutation to
    mutation_application: MutationApplication,

    // Configuration for time-varying strategies
    /// Maximum iterations (for time-varying strategies like TVAC)
    max_iterations: usize,

    // Stop rules
    /// Improvement stop rule (None = disabled)
    improvement_stop: Option<ImprovementStop<F>>,
    /// Radius stop rule: tolerance on the swarm radius relative to the size of the search box
    /// (None = disabled)
    radius_stop: Option<F>,
    /// Best costs of the last iterations, for the improvement stop rule
    best_costs: VecDeque<F>,

    // Utilities
    /// Random number generator
    rng_generator: R,
}

impl<P, F> ParticleSwarm<P, F, rand::rngs::StdRng>
where
    P: Clone + SyncAlias + ArgminSub<P, P> + ArgminMul<F, P> + ArgminRandom + ArgminZeroLike,
    F: ArgminFloat,
{
    /// Construct a new instance of `ParticleSwarm`
    ///
    /// Takes the number of particles and bounds on the search space as inputs. `bounds` is a tuple
    /// `(lower_bound, upper_bound)`, where `lower_bound` and `upper_bound` are of the same type as
    /// the position of a particle (`P`) and of the same length as the problem as dimensions.
    /// Every bound must be finite, and so must twice the distance between the bounds: the swarm
    /// draws its positions between the bounds and its velocities between `-(max - min)` and
    /// `max - min`. [`init`](`Solver::init`) returns an error otherwise.
    ///
    /// The inertia weight on velocity and the social and cognitive acceleration factors can be
    /// adapted with [`with_inertia_factor`](`ParticleSwarm::with_inertia_factor`),
    /// [`with_cognitive_factor`](`ParticleSwarm::with_cognitive_factor`) and
    /// [`with_social_factor`](`ParticleSwarm::with_social_factor`), respectively.
    ///
    /// The weights and acceleration factors default to:
    ///
    /// * inertia: `1/(2 * ln(2))`
    /// * cognitive: `0.5 + ln(2)`
    /// * social: `0.5 + ln(2)`
    ///
    /// # Configuration Options
    ///
    /// **Inertia weight:**
    /// * [`with_inertia_factor`](`ParticleSwarm::with_inertia_factor`) - Constant inertia weight (default: `1/(2*ln(2))`)
    /// * [`with_chaotic_inertia`](`ParticleSwarm::with_chaotic_inertia`) - Chaotic inertia weight using logistic map
    ///
    /// **Acceleration coefficients:**
    /// * [`with_cognitive_factor`](`ParticleSwarm::with_cognitive_factor`) and [`with_social_factor`](`ParticleSwarm::with_social_factor`) - Constant coefficients (default: `0.5+ln(2)` each)
    /// * [`with_tvac`](`ParticleSwarm::with_tvac`) - Time-varying coefficients
    ///
    /// **Population initialization:**
    /// * [`with_initialization_strategy`](`ParticleSwarm::with_initialization_strategy`) - Choose strategy (default: UniformRandom)
    ///
    /// **Velocity control:**
    /// * [`with_velocity_clamping`](`ParticleSwarm::with_velocity_clamping`) - Limit velocity magnitude (default: None)
    /// * [`with_velocity_mutation`](`ParticleSwarm::with_velocity_mutation`) - Reinitialize near-zero velocities (default: None)
    ///
    /// **Mutation:**
    /// * [`with_mutation`](`ParticleSwarm::with_mutation`) - Apply Gaussian or Cauchy mutation to particles (default: None)
    ///
    /// **Stop rules:**
    /// * [`with_improvement_stop`](`ParticleSwarm::with_improvement_stop`) - Stop when the best cost stops improving (default: None)
    /// * [`with_radius_stop`](`ParticleSwarm::with_radius_stop`) - Stop when the swarm has gathered around the best position (default: None)
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> = ParticleSwarm::new((lower_bound, upper_bound), 40);
    /// ```
    ///
    /// # Panics
    ///
    /// The lower and the upper bound must have the same, non-zero length. `init` subtracts one
    /// from the other, and the subtraction of a type such as `Vec` panics on other lengths. The
    /// swarm cannot check the length of a generic `P`.
    pub fn new(bounds: (P, P), num_particles: usize) -> Self {
        ParticleSwarm {
            // Core PSO parameters
            bounds,
            num_particles,
            // PSO strategy parameters
            inertia_strategy: InertiaWeightStrategy::default(),
            acceleration_strategy: AccelerationCoefficientStrategy::default(),
            // Population initialization
            initialization_strategy: InitializationStrategy::UniformRandom,
            // Velocity control
            velocity_clamp_factor: None,
            velocity_mutation_threshold: None,
            // Mutation parameters
            mutation_strategy: MutationStrategy::None,
            mutation_probability: float!(0.0),
            mutation_application: MutationApplication::None,
            // Configuration for time-varying strategies
            max_iterations: 1000,
            // Stop rules
            improvement_stop: None,
            radius_stop: None,
            best_costs: VecDeque::new(),
            // Utilities
            rng_generator: rand::make_rng::<rand::rngs::StdRng>(),
        }
    }
}
impl<P, F, R0> ParticleSwarm<P, F, R0>
where
    P: Clone + SyncAlias + ArgminSub<P, P> + ArgminMul<F, P> + ArgminRandom + ArgminZeroLike,
    F: ArgminFloat,
    R0: Rng,
{
    /// Set the random number generator
    ///
    /// Defaults to `rand::make_rng::<rand::rngs::StdRng>()`
    ///
    /// # Example
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # use rand::SeedableRng;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///     .with_rng_generator(rand_xoshiro::Xoroshiro128Plus::seed_from_u64(1729));
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_rng_generator<R1: Rng>(self, generator: R1) -> ParticleSwarm<P, F, R1> {
        ParticleSwarm {
            // Core PSO parameters
            bounds: self.bounds,
            num_particles: self.num_particles,
            // PSO strategy parameters
            inertia_strategy: self.inertia_strategy,
            acceleration_strategy: self.acceleration_strategy,
            // Population initialization
            initialization_strategy: self.initialization_strategy,
            // Velocity control
            velocity_clamp_factor: self.velocity_clamp_factor,
            velocity_mutation_threshold: self.velocity_mutation_threshold,
            // Mutation parameters
            mutation_strategy: self.mutation_strategy,
            mutation_probability: self.mutation_probability,
            mutation_application: self.mutation_application,
            // Configuration for time-varying strategies
            max_iterations: self.max_iterations,
            // Stop rules
            improvement_stop: self.improvement_stop,
            radius_stop: self.radius_stop,
            best_costs: self.best_costs,
            // Utilities
            rng_generator: generator,
        }
    }
}

impl<P, F, R> ParticleSwarm<P, F, R>
where
    P: Clone
        + SyncAlias
        + ArgminSub<P, P>
        + ArgminMul<F, P>
        + ArgminRandom
        + ArgminZeroLike
        + ArgminAdd<P, P>
        + ArgminMinMax,
    F: ArgminFloat,
    R: Rng,
{
    /// Set constant inertia factor on particle velocity
    ///
    /// Defaults to `1/(2 * ln(2))`.
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40).with_inertia_factor(0.5)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_inertia_factor(mut self, factor: F) -> Result<Self, Error> {
        if factor < float!(0.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: inertia factor must be >=0."
            ));
        }
        self.inertia_strategy = InertiaWeightStrategy::Constant(factor);
        Ok(self)
    }

    /// Enable chaotic inertia weight using logistic map
    ///
    /// Uses a logistic map (z_next = 4 * z * (1 - z)) to generate chaotic variation in the
    /// inertia weight. This helps particles escape local optima through non-linear dynamics.
    ///
    /// # Arguments
    ///
    /// * `w_min` - Minimum inertia weight
    /// * `w_max` - Maximum inertia weight
    ///
    /// The chaotic state z in (0,1) is mapped to w in [w_min, w_max].
    ///
    /// # Reference
    ///
    /// Liu, B., Wang, L., Jin, Y. H., Tang, F., & Huang, D. X. (2005). Improved particle swarm
    /// optimization combined with chaos. Chaos, Solitons & Fractals, 25(5), 1261-1271.
    /// <https://doi.org/10.1016/j.chaos.2004.11.095>
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///         .with_chaotic_inertia(0.4, 0.9)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_chaotic_inertia(mut self, w_min: F, w_max: F) -> Result<Self, Error> {
        if w_min < float!(0.0) || w_max < float!(0.0) || w_min >= w_max {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: chaotic inertia range must satisfy 0 <= w_min < w_max."
            ));
        }
        self.inertia_strategy = InertiaWeightStrategy::Chaotic {
            w_min,
            w_max,
            state: float!(0.7), // Initialize to avoid fixed points (0, 0.5, 1.0)
        };
        Ok(self)
    }

    /// Set cognitive acceleration factor
    ///
    /// Defaults to `0.5 + ln(2)`.
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40).with_cognitive_factor(1.1)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_cognitive_factor(mut self, factor: F) -> Result<Self, Error> {
        if factor < float!(0.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: cognitive factor must be >=0."
            ));
        }
        // Update or create constant acceleration strategy
        match self.acceleration_strategy {
            AccelerationCoefficientStrategy::Constant { social, .. } => {
                self.acceleration_strategy = AccelerationCoefficientStrategy::Constant {
                    cognitive: factor,
                    social,
                };
            }
            _ => {
                self.acceleration_strategy = AccelerationCoefficientStrategy::Constant {
                    cognitive: factor,
                    social: float!(0.5 + 2.0f64.ln()),
                };
            }
        }
        Ok(self)
    }

    /// Set social acceleration factor
    ///
    /// Defaults to `0.5 + ln(2)`.
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40).with_social_factor(1.1)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_social_factor(mut self, factor: F) -> Result<Self, Error> {
        if factor < float!(0.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: social factor must be >=0."
            ));
        }
        // Update or create constant acceleration strategy
        match self.acceleration_strategy {
            AccelerationCoefficientStrategy::Constant { cognitive, .. } => {
                self.acceleration_strategy = AccelerationCoefficientStrategy::Constant {
                    cognitive,
                    social: factor,
                };
            }
            _ => {
                self.acceleration_strategy = AccelerationCoefficientStrategy::Constant {
                    cognitive: float!(0.5 + 2.0f64.ln()),
                    social: factor,
                };
            }
        }
        Ok(self)
    }

    /// Enable Time-Varying Acceleration Coefficients (TVAC)
    ///
    /// TVAC adjusts cognitive (c1) and social (c2) acceleration coefficients over iterations
    /// to balance exploration and exploitation. Typically, c1 decreases and c2 increases over
    /// time to shift from exploration to exploitation.
    ///
    /// # Reference
    ///
    /// Ratnaweera, A., Halgamuge, S. K., & Watson, H. C. (2004). Self-organizing hierarchical
    /// particle swarm optimizer with time-varying acceleration coefficients. IEEE Transactions on
    /// Evolutionary Computation, 8(3), 240-255. <https://doi.org/10.1109/TEVC.2004.826071>
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// // Cognitive factor decreases from 2.5 to 0.5
    /// // Social factor increases from 0.5 to 2.5
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///         .with_tvac(2.5, 0.5, 0.5, 2.5, 1000)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_tvac(
        mut self,
        c1_initial: F,
        c1_final: F,
        c2_initial: F,
        c2_final: F,
        max_iterations: usize,
    ) -> Result<Self, Error> {
        if c1_initial < float!(0.0)
            || c1_final < float!(0.0)
            || c2_initial < float!(0.0)
            || c2_final < float!(0.0)
        {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: TVAC parameters must be >=0."
            ));
        }
        self.acceleration_strategy = AccelerationCoefficientStrategy::TimeVarying {
            c1_initial,
            c1_final,
            c2_initial,
            c2_final,
        };
        self.max_iterations = max_iterations;
        Ok(self)
    }

    /// Set particle initialization strategy
    ///
    /// Choose between different strategies for initializing particle positions:
    ///
    /// - **UniformRandom** (default): Standard uniform random initialization
    /// - **LatinHypercube**: Latin Hypercube Sampling ensures uniform distribution across search
    ///   space by dividing each dimension into equal intervals and sampling once from each
    ///   interval. Better initial coverage than random, especially in high dimensions.
    /// - **OppositionBased**: Opposition-Based Learning generates both random and opposite
    ///   positions, then selects the best particles. Improves initial population quality.
    ///
    /// # References
    ///
    /// - Jakubcová, M., Máca, P., & Pech, P. (2014). A Comparison of Selected Modifications
    ///   of the Particle Swarm Optimization Algorithm. Journal of Applied Mathematics, 2014,
    ///   293087. <https://doi.org/10.1155/2014/293087>
    /// - Kazimipour, B., Li, X., & Qin, A. K. (2014). A review of population initialization
    ///   techniques for evolutionary algorithms. In 2014 IEEE Congress on Evolutionary Computation
    ///   (CEC) (pp. 2585-2592). <https://doi.org/10.1109/CEC.2014.6900618>
    /// - Tizhoosh, H. R. (2005). Opposition-Based Learning: A New Scheme for Machine
    ///   Intelligence. In Proceedings of International Conference on Computational Intelligence for
    ///   Modelling Control and Automation (CIMCA 2005) (Vol. I, pp. 695-701). Vienna, Austria.
    ///   <https://doi.org/10.1109/CIMCA.2005.1631345>
    /// - Wang, H., Wu, Z., Rahnamayan, S., Liu, Y., & Ventresca, M. (2011). Enhancing particle
    ///   swarm optimization using generalized opposition-based learning. Information Sciences,
    ///   181(20), 4699-4714. <https://doi.org/10.1016/j.ins.2011.03.016>
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::{ParticleSwarm, InitializationStrategy};
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// // Use Latin Hypercube Sampling
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
    ///         .with_initialization_strategy(InitializationStrategy::LatinHypercube);
    ///
    /// // Use Opposition-Based Learning
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///         .with_initialization_strategy(InitializationStrategy::OppositionBased);
    /// ```
    pub fn with_initialization_strategy(mut self, strategy: InitializationStrategy) -> Self {
        self.initialization_strategy = strategy;
        self
    }

    /// Enable velocity clamping
    ///
    /// Limits particle velocities to prevent explosive behavior. The velocity is clamped to
    /// `+-clamp_factor * (upper_bound - lower_bound)` component-wise.
    ///
    /// # Arguments
    ///
    /// * `clamp_factor` - Fraction of search space range (typically 0.1 to 0.2)
    ///
    /// # Reference
    ///
    /// Shi, Y., & Eberhart, R. C. (1998). A modified particle swarm optimizer. In Proceedings
    /// of the 1998 IEEE International Conference on Evolutionary Computation, IEEE World Congress
    /// on Computational Intelligence (pp. 69-73). Anchorage, AK, USA.
    /// <https://doi.org/10.1109/ICEC.1998.699146>
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///         .with_velocity_clamping(0.2)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_velocity_clamping(mut self, clamp_factor: F) -> Result<Self, Error> {
        if clamp_factor <= float!(0.0) || clamp_factor > float!(1.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: velocity clamp factor must be in (0, 1]."
            ));
        }
        self.velocity_clamp_factor = Some(clamp_factor);
        Ok(self)
    }

    /// Enable velocity mutation when velocity approaches zero
    ///
    /// Reinitializes velocity components when they fall below a threshold, preventing
    /// particle stagnation. This is part of the HPSO (Hierarchical PSO) approach.
    ///
    /// # Arguments
    ///
    /// * `threshold` - Velocity threshold below which reinitialization occurs
    ///   (typically 0.001 to 0.01)
    ///
    /// # Reference
    ///
    /// Ratnaweera, A., Halgamuge, S. K., & Watson, H. C. (2004). Self-organizing hierarchical
    /// particle swarm optimizer with time-varying acceleration coefficients. IEEE Transactions on
    /// Evolutionary Computation, 8(3), 240-255. <https://doi.org/10.1109/TEVC.2004.826071>
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///         .with_velocity_mutation(0.001)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_velocity_mutation(mut self, threshold: F) -> Result<Self, Error> {
        if threshold < float!(0.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: velocity mutation threshold must be >=0."
            ));
        }
        self.velocity_mutation_threshold = Some(threshold);
        Ok(self)
    }

    /// Enable mutation with specified strategy and application method
    ///
    /// Applies Gaussian or Cauchy mutation to particles with specified probability
    /// to help escape local optima. Cauchy mutation has heavier tails and provides larger jumps,
    /// making it more effective for escaping local optima.
    ///
    /// The mutation can be applied to different sets of particles:
    /// - `MutationApplication::None`: No mutation (default)
    /// - `MutationApplication::GlobalBestOnly`: Only mutate the global best (most efficient)
    /// - `MutationApplication::AllParticles`: Mutate all particles (maximum diversity)
    /// - `MutationApplication::BelowAverage`: Mutate below-average particles (balanced)
    ///
    /// # Arguments
    ///
    /// * `strategy` - Mutation strategy (Gaussian or Cauchy with distribution parameter)
    /// * `probability` - Probability of mutation per iteration (typically 0.01 to 0.1)
    /// * `application` - Which particles to apply mutation to
    ///
    /// # References
    ///
    /// - Stacey, A., Jancic, M., & Grundy, I. (2003). Particle swarm optimization with mutation.
    ///   In Proceedings of the 2003 Congress on Evolutionary Computation (CEC 2003) (Vol. 2, pp.
    ///   1425-1430). Canberra, Australia. <https://doi.org/10.1109/CEC.2003.1299838>
    /// - Yao, X., Liu, Y., & Lin, G. (1999). Evolutionary programming made faster. IEEE
    ///   Transactions on Evolutionary Computation, 3(2), 82-102.
    ///   <https://doi.org/10.1109/4235.771163>
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::{ParticleSwarm, MutationStrategy, MutationApplication};
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// // Use Cauchy mutation on below-average particles with probability=0.05
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///         .with_mutation(MutationStrategy::Cauchy(0.1), 0.05, MutationApplication::BelowAverage)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_mutation(
        mut self,
        strategy: MutationStrategy,
        probability: F,
        application: MutationApplication,
    ) -> Result<Self, Error> {
        if probability < float!(0.0) || probability > float!(1.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: mutation probability must be in [0, 1]."
            ));
        }
        self.mutation_strategy = strategy;
        self.mutation_probability = probability;
        self.mutation_application = application;
        Ok(self)
    }

    /// Stop when the best cost stops improving
    ///
    /// The run stops with [`SolverConverged`](`TerminationReason::SolverConverged`) when the best
    /// cost improved by at most `tol_abs + tol_rel * |best cost|` over the last `window`
    /// iterations. With both tolerances 0, it stops when the best cost did not improve at all.
    /// A swarm can stall for some iterations and then improve again, so a short window can stop
    /// it early.
    /// Off by default. The rule reads the best costs only: it draws no random numbers, so a run
    /// is the same as without it up to the iteration where it stops.
    ///
    /// # Arguments
    ///
    /// * `window` - Number of iterations over which the improvement is measured (must be > 0)
    /// * `tol_abs` - Absolute tolerance on the improvement (must be >= 0)
    /// * `tol_rel` - Tolerance on the improvement relative to the best cost (must be >= 0)
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40)
    ///         .with_improvement_stop(20, 1e-10, 1e-8)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_improvement_stop(
        mut self,
        window: u64,
        tol_abs: F,
        tol_rel: F,
    ) -> Result<Self, Error> {
        if window == 0 {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: improvement stop `window` must be > 0."
            ));
        }
        if tol_abs.is_nan() || tol_abs < float!(0.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: improvement stop `tol_abs` must be >= 0."
            ));
        }
        if tol_rel.is_nan() || tol_rel < float!(0.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: improvement stop `tol_rel` must be >= 0."
            ));
        }
        self.improvement_stop = Some(ImprovementStop {
            window,
            tol_abs,
            tol_rel,
        });
        Ok(self)
    }

    /// Stop when the swarm has gathered around the best position
    ///
    /// The run stops with [`SolverConverged`](`TerminationReason::SolverConverged`) when the
    /// largest distance of a particle's position from the best position, divided by the size of
    /// the search box (the norm of `upper_bound - lower_bound`), is at most `tol`. This is the
    /// maximum distance criterion of Zielinski and Laur (2007), relative to the search box.
    /// Off by default. The rule reads the positions only: it draws no random numbers, so a run
    /// is the same as without it up to the iteration where it stops.
    ///
    /// Mutation and velocity mutation scatter the swarm again, so with them the radius can stay
    /// above `tol`.
    ///
    /// # Arguments
    ///
    /// * `tol` - Tolerance on the swarm radius relative to the size of the search box
    ///   (must be >= 0)
    ///
    /// # Reference
    ///
    /// Zielinski, K., & Laur, R. (2007). Stopping criteria for a constrained single-objective
    /// particle swarm optimization algorithm. Informatica, 31(1), 51-59.
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::ParticleSwarm;
    /// # use argmin::core::Error;
    /// # fn main() -> Result<(), Error> {
    /// # let lower_bound: Vec<f64> = vec![-1.0, -1.0];
    /// # let upper_bound: Vec<f64> = vec![1.0, 1.0];
    /// let pso: ParticleSwarm<_, f64, _> =
    ///     ParticleSwarm::new((lower_bound, upper_bound), 40).with_radius_stop(1e-6)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_radius_stop(mut self, tol: F) -> Result<Self, Error> {
        if tol.is_nan() || tol < float!(0.0) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: radius stop `tol` must be >= 0."
            ));
        }
        self.radius_stop = Some(tol);
        Ok(self)
    }

    /// Keep the best cost of an iteration for the improvement stop rule
    ///
    /// Keeps the last `window + 1` best costs, so that the oldest one is `window` iterations
    /// old.
    fn record_best_cost(&mut self, best_cost: F) {
        if let Some(stop) = self.improvement_stop {
            self.best_costs.push_back(best_cost);
            while self.best_costs.len() as u64 > stop.window + 1 {
                self.best_costs.pop_front();
            }
        }
    }

    /// Whether the best cost improved by at most the tolerance over the last `window`
    /// iterations
    fn improvement_converged(&self) -> bool {
        let Some(stop) = self.improvement_stop else {
            return false;
        };
        match (self.best_costs.front(), self.best_costs.back()) {
            (Some(&oldest), Some(&newest)) if self.best_costs.len() as u64 > stop.window => {
                // Equal costs did not improve, also when both are `+∞`, where the difference
                // is NaN.
                oldest == newest || oldest - newest <= stop.tol_abs + stop.tol_rel * newest.abs()
            }
            _ => false,
        }
    }

    /// Whether every particle is within `tol` times the size of the search box from the best
    /// position
    ///
    /// The L2 norm of the box overflows for bounds that `check_bounds` accepts, such as
    /// `±1e200` in two dimensions. Then every vector is scaled by the smallest positive float,
    /// a power of two, and next by the inverse of the norm of the scaled box. The box then has
    /// a norm near 1, and the radius its share of it, so a small radius does not square to 0.
    /// A position outside the box, which only a population given to `init` can have, can make
    /// the radius infinite: then the stop does not fire.
    fn radius_converged(&self, state: &PopulationState<Particle<P, F>, F>) -> bool
    where
        P: ArgminL2Norm<F>,
    {
        let Some(tol) = self.radius_stop else {
            return false;
        };
        let (Some(best), Some(population)) = (state.get_param(), state.get_population()) else {
            return false;
        };
        let (min, max) = &self.bounds;
        let width = max.sub(min);
        let scaled = !width.l2_norm().is_finite();
        let tiny = F::min_positive_value();
        let inverse = if scaled {
            float!(1.0) / width.mul(&tiny).l2_norm()
        } else {
            float!(1.0)
        };
        let norm = |x: &P| -> F {
            if scaled {
                x.mul(&tiny).mul(&inverse).l2_norm()
            } else {
                x.l2_norm()
            }
        };
        let radius = population
            .iter()
            .map(|p| norm(&p.position.sub(&best.position)))
            .fold(float!(0.0), F::max);
        radius <= tol * norm(&width)
    }

    /// Get current cognitive and social coefficients based on strategy
    fn get_acceleration_coefficients(&mut self, current_iter: u64) -> (F, F) {
        match &mut self.acceleration_strategy {
            AccelerationCoefficientStrategy::Constant { cognitive, social } => {
                (*cognitive, *social)
            }
            AccelerationCoefficientStrategy::TimeVarying {
                c1_initial,
                c1_final,
                c2_initial,
                c2_final,
            } => {
                let progress = F::from_u64(current_iter).unwrap()
                    / F::from_u64(self.max_iterations as u64).unwrap();

                let cognitive = *c1_initial + (*c1_final - *c1_initial) * progress;
                let social = *c2_initial + (*c2_final - *c2_initial) * progress;
                (cognitive, social)
            }
        }
    }

    /// Get current inertia weight based on strategy
    fn get_inertia_weight(&mut self) -> F {
        match &mut self.inertia_strategy {
            InertiaWeightStrategy::Constant(weight) => *weight,
            InertiaWeightStrategy::Chaotic {
                w_min,
                w_max,
                state,
            } => {
                // Logistic map: z_next = 4 * z * (1 - z)
                *state = float!(4.0) * *state * (float!(1.0) - *state);

                // Map chaotic state to inertia weight range
                *w_min + (*w_max - *w_min) * *state
            }
        }
    }

    /// Apply mutation to a particle position
    ///
    /// This method is called based on the mutation application strategy to mutate
    /// particle positions. The mutation respects the mutation probability parameter.
    fn apply_mutation(&mut self, position: &P) -> P
    where
        P: ArgminAdd<P, P>,
    {
        if self.rng_generator.random::<f64>() >= self.mutation_probability.to_f64().unwrap() {
            return position.clone();
        }

        let (min, max) = &self.bounds;
        let range = max.sub(min);

        match self.mutation_strategy {
            MutationStrategy::None => position.clone(),
            MutationStrategy::Gaussian(sigma) => {
                let length = Normal::new(0.0, sigma)
                    .unwrap()
                    .sample(&mut self.rng_generator);
                let mutated = position.add(&Self::mutation_step(
                    &mut self.rng_generator,
                    &range,
                    length,
                ));
                P::min(&P::max(&mutated, min), max)
            }
            MutationStrategy::Cauchy(scale) => {
                let length = Cauchy::new(0.0, scale)
                    .unwrap()
                    .sample(&mut self.rng_generator);
                let mutated = position.add(&Self::mutation_step(
                    &mut self.rng_generator,
                    &range,
                    length,
                ));
                P::min(&P::max(&mutated, min), max)
            }
        }
    }

    /// The step of a mutation of `length` drawn from its distribution
    ///
    /// The step of coordinate `k` is `length * u_k * (max_k - min_k)`, with every `u_k` uniform
    /// on `[-1, 1]` and drawn on its own. One length for the whole step, but a direction drawn
    /// at random: a step of `length` along `max - min` would move every particle parallel to
    /// the diagonal of the search box.
    fn mutation_step(rng: &mut R, range: &P, length: f64) -> P {
        let direction = P::rand_from_range(&range.mul(&float!(-1.0)), range, rng);
        direction.mul(&F::from_f64(length).unwrap())
    }

    /// Apply velocity mutation for near-zero velocity
    ///
    /// Checks if the velocity magnitude (L2 norm) falls below a threshold and
    /// reinitializes the entire velocity vector if so. This prevents particle stagnation
    /// by ensuring particles maintain some minimum velocity.
    fn mutate_velocity(&mut self, velocity: &P) -> P
    where
        P: ArgminL2Norm<F>,
    {
        let threshold = match self.velocity_mutation_threshold {
            Some(t) => t,
            None => return velocity.clone(),
        };

        let (min, max) = &self.bounds;
        let delta = max.sub(min);
        let delta_neg = delta.mul(&float!(-1.0));

        // Calculate the L2 norm (magnitude) of the velocity
        let velocity_magnitude = velocity.l2_norm();

        // Calculate the L2 norm of the search space range as a reference
        let range_magnitude = delta.l2_norm();

        // If velocity magnitude is below threshold fraction of the range, reinitialize
        if velocity_magnitude < threshold * range_magnitude {
            // Generate new random velocity
            P::rand_from_range(&delta_neg, &delta, &mut self.rng_generator)
        } else {
            velocity.clone()
        }
    }

    /// Initializes all particles randomly and sorts them by their cost function values
    fn initialize_particles<O: CostFunction<Param = P, Output = F> + SyncAlias>(
        &mut self,
        problem: &mut Problem<O>,
    ) -> Result<Vec<Particle<P, F>>, Error>
    where
        P: ArgminAdd<P, P> + ArgminMul<P, P> + ArgminSignum,
    {
        let (mut positions, velocities) = self.initialize_positions_and_velocities();

        // Apply Opposition-Based Learning if enabled
        if matches!(
            self.initialization_strategy,
            InitializationStrategy::OppositionBased
        ) {
            let (min, max) = &self.bounds;
            let opposite_positions: Vec<P> = positions
                .iter()
                .map(|pos| {
                    // Opposite position: opp = lower_bound + upper_bound - position
                    min.add(max).sub(pos)
                })
                .collect();

            // Evaluate both populations
            let costs = costs_of(problem, &positions)?;
            let opposite_costs = costs_of(problem, &opposite_positions)?;

            // Combine and select best num_particles
            let mut combined: Vec<(P, F)> = positions
                .into_iter()
                .zip(costs)
                .chain(opposite_positions.into_iter().zip(opposite_costs))
                .collect();

            combined.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            positions = combined
                .into_iter()
                .take(self.num_particles)
                .map(|(p, _)| p)
                .collect();
        }

        let costs = costs_of(problem, &positions)?;

        let velocities = if matches!(
            self.initialization_strategy,
            InitializationStrategy::OppositionBased
        ) {
            // Need to regenerate velocities if we selected from combined population
            let (min, max) = &self.bounds;
            let delta = max.sub(min);
            let delta_neg = delta.mul(&float!(-1.0));
            (0..self.num_particles)
                .map(|_| P::rand_from_range(&delta_neg, &delta, &mut self.rng_generator))
                .collect()
        } else {
            velocities
        };

        let mut particles = positions
            .into_iter()
            .zip(velocities)
            .zip(costs)
            .map(|((p, v), c)| Particle::new(p, c, v))
            .collect::<Vec<_>>();

        // sort them, such that the first one is the best one
        particles.sort_by(|a, b| {
            a.cost
                .partial_cmp(&b.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        Ok(particles)
    }

    /// Checks that the swarm can draw inside its bounds.
    ///
    /// Positions are drawn between the bounds and velocities between `-Δ` and `Δ`, with
    /// `Δ = max - min`, and a uniform draw needs a finite range. So each bound and `2Δ` must be
    /// finite, and the error names the first one that is not.
    fn check_bounds(&self) -> Result<(), Error>
    where
        P: ArgminSub<P, P> + ArgminMul<F, P> + ArgminL2Norm<F>,
    {
        let (min, max) = &self.bounds;
        if !is_finite(min) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: the lower bound is not finite"
            ));
        }
        if !is_finite(max) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: the upper bound is not finite"
            ));
        }
        if !is_finite(&max.sub(min).mul(&float!(2.0))) {
            return Err(argmin_error!(
                InvalidParameter,
                "`ParticleSwarm`: the bounds are too far apart. Twice the distance between them \
                 is not finite"
            ));
        }
        Ok(())
    }

    /// Latin Hypercube Sampling of `n` positions between `min` and `min + delta`
    ///
    /// Each coordinate is divided into `n` intervals of width `delta / n`, and every interval
    /// holds the coordinate of one position. The interval of a position is drawn on its own in
    /// each coordinate: it is the rank of the position among `n` uniform draws of that
    /// coordinate, a random permutation of `0..n` for every coordinate. `P` gives no access to
    /// its elements, so the rank is counted with the sign of the differences,
    /// `rank_i = (n - 1 + sum_{j != i} sign(r_i - r_j)) / 2`, and the position is
    /// `min + delta * (rank_i + u_i) / n`, with `u_i` uniform on `[0, 1]` in every coordinate.
    /// A coordinate with `delta = 0` stays at `min`.
    fn latin_hypercube(rng: &mut R, n: usize, min: &P, delta: &P) -> Vec<P>
    where
        P: ArgminMul<P, P> + ArgminSignum,
    {
        let zero = delta.zero_like();
        let draws: Vec<P> = (0..n)
            .map(|_| P::rand_from_range(&zero, delta, rng))
            .collect();
        let n_f = F::from_usize(n).unwrap();
        // delta * (n - 1) / (2 n): the rank of a position with as many draws below as above
        let middle = delta.mul(&((n_f - float!(1.0)) / (float!(2.0) * n_f)));
        (0..n)
            .map(|i| {
                let signs = draws
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .fold(zero.clone(), |sum, (_, draw)| {
                        sum.add(&draws[i].sub(draw).signum())
                    });
                // delta * rank_i / n
                let start =
                    middle.add(&delta.mul(&signs).mul(&(float!(1.0) / (float!(2.0) * n_f))));
                // delta * u_i / n
                let offset = P::rand_from_range(&zero, delta, rng).mul(&(float!(1.0) / n_f));
                min.add(&start).add(&offset)
            })
            .collect()
    }

    /// Initializes positions and velocities for all particles
    fn initialize_positions_and_velocities(&mut self) -> (Vec<P>, Vec<P>)
    where
        P: ArgminMul<P, P> + ArgminSignum,
    {
        let (min, max) = &self.bounds;
        let delta = max.sub(min);
        let delta_neg = delta.mul(&float!(-1.0));

        let positions = match self.initialization_strategy {
            InitializationStrategy::UniformRandom | InitializationStrategy::OppositionBased => {
                // Standard uniform random initialization
                // OppositionBased uses this, then adds opposite positions in initialize_particles
                (0..self.num_particles)
                    .map(|_| P::rand_from_range(min, max, &mut self.rng_generator))
                    .collect()
            }
            InitializationStrategy::LatinHypercube => {
                Self::latin_hypercube(&mut self.rng_generator, self.num_particles, min, &delta)
            }
        };

        let velocities = (0..self.num_particles)
            .map(|_| P::rand_from_range(&delta_neg, &delta, &mut self.rng_generator))
            .collect();

        (positions, velocities)
    }
}

/// Whether every element of `x` is finite.
///
/// `P` is generic and `argmin-math` has no finiteness trait, so the check scales `x` by the
/// smallest positive float before its L2 norm: an element that is not finite stays so, and a
/// finite one becomes small enough that its square cannot overflow.
fn is_finite<P, F>(x: &P) -> bool
where
    P: ArgminMul<F, P> + ArgminL2Norm<F>,
    F: ArgminFloat,
{
    x.mul(&F::min_positive_value()).l2_norm().is_finite()
}

impl<O, P, F, R> Solver<O, PopulationState<Particle<P, F>, F>> for ParticleSwarm<P, F, R>
where
    O: CostFunction<Param = P, Output = F> + SyncAlias,
    P: Clone
        + SyncAlias
        + ArgminAdd<P, P>
        + ArgminSub<P, P>
        + ArgminMul<F, P>
        + ArgminZeroLike
        + ArgminRandom
        + ArgminMinMax
        + ArgminL2Norm<F>
        + ArgminMul<P, P>
        + ArgminSignum,
    F: ArgminFloat,
    R: Rng,
{
    fn name(&self) -> &str {
        "Particle Swarm Optimization"
    }

    fn init(
        &mut self,
        problem: &mut Problem<O>,
        mut state: PopulationState<Particle<P, F>, F>,
    ) -> Result<(PopulationState<Particle<P, F>, F>, Option<KV>), Error> {
        // A provided population still draws velocities between the bounds when they mutate.
        self.check_bounds()?;
        // Users can provide a population or it will be randomly created.
        let particles = match state.take_population() {
            Some(mut particles) if particles.len() == self.num_particles => {
                for particle in particles.iter_mut() {
                    particle.cost = worst_if_nan(particle.cost);
                    particle.best_cost = worst_if_nan(particle.best_cost);
                }
                // sort them first
                particles.sort_by(|a, b| {
                    a.cost
                        .partial_cmp(&b.cost)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                particles
            }
            Some(particles) => {
                return Err(argmin_error!(
                    InvalidParameter,
                    format!(
                        "`ParticleSwarm`: Provided list of particles is of length {}, expected {}",
                        particles.len(),
                        self.num_particles
                    )
                ))
            }
            None => self.initialize_particles(problem)?,
        };

        self.best_costs.clear();
        self.record_best_cost(particles[0].cost);

        Ok((
            state
                .individual(particles[0].clone())
                .cost(particles[0].cost)
                .population(particles),
            None,
        ))
    }

    /// Perform one iteration of algorithm
    fn next_iter(
        &mut self,
        problem: &mut Problem<O>,
        mut state: PopulationState<Particle<P, F>, F>,
    ) -> Result<(PopulationState<Particle<P, F>, F>, Option<KV>), Error> {
        // Get current coefficients and weights based on strategies
        let current_iter = state.get_iter();
        let (weight_cognitive, weight_social) = self.get_acceleration_coefficients(current_iter);
        let weight_inertia = self.get_inertia_weight();

        let mut best_particle = state.take_individual().ok_or_else(argmin_error_closure!(
            PotentialBug,
            "`ParticleSwarm`: No current best individual in state."
        ))?;
        let mut best_cost = state.get_cost();
        let mut particles = state.take_population().ok_or_else(argmin_error_closure!(
            PotentialBug,
            "`ParticleSwarm`: No population in state."
        ))?;

        let zero = P::zero_like(&best_particle.position);

        // Calculate velocity clamp bounds if enabled
        let velocity_bounds = if let Some(clamp_factor) = self.velocity_clamp_factor {
            let (min, max) = &self.bounds;
            let range = max.sub(min);
            let v_max = range.mul(&clamp_factor);
            let v_min = v_max.mul(&float!(-1.0));
            Some((v_min, v_max))
        } else {
            None
        };

        let positions: Vec<_> = particles
            .iter_mut()
            .map(|p| {
                // New velocity is composed of
                // 1) previous velocity (momentum),
                // 2) motion toward particle optimum and
                // 3) motion toward global optimum.

                // ad 1)
                let momentum = p.velocity.mul(&weight_inertia);

                // ad 2)
                let to_optimum = p.best_position.sub(&p.position);
                let pull_to_optimum =
                    P::rand_from_range(&zero, &to_optimum, &mut self.rng_generator);
                let pull_to_optimum = pull_to_optimum.mul(&weight_cognitive);

                // ad 3)
                let to_global_optimum = best_particle.position.sub(&p.position);
                let pull_to_global_optimum =
                    P::rand_from_range(&zero, &to_global_optimum, &mut self.rng_generator)
                        .mul(&weight_social);

                p.velocity = momentum.add(&pull_to_optimum).add(&pull_to_global_optimum);

                // Apply velocity clamping if enabled
                if let Some((ref v_min, ref v_max)) = velocity_bounds {
                    p.velocity = P::min(&P::max(&p.velocity, v_min), v_max);
                }

                // Apply velocity mutation if enabled (simplified)
                p.velocity = self.mutate_velocity(&p.velocity);

                let new_position = p.position.add(&p.velocity);

                // Limit to search window
                p.position = P::min(&P::max(&new_position, &self.bounds.0), &self.bounds.1);
                &p.position
            })
            .collect();

        let costs = costs_of(problem, &positions)?;

        for (p, c) in particles.iter_mut().zip(costs.into_iter()) {
            p.cost = c;

            if p.cost < p.best_cost {
                p.best_position = p.position.clone();
                p.best_cost = p.cost;

                if p.cost < best_cost {
                    best_particle.position = p.position.clone();
                    best_particle.best_position = p.position.clone();
                    best_particle.cost = p.cost;
                    best_particle.best_cost = p.cost;
                    best_cost = p.cost;
                }
            }
        }

        // Apply mutation based on the selected application strategy
        if !matches!(self.mutation_strategy, MutationStrategy::None)
            && !matches!(self.mutation_application, MutationApplication::None)
        {
            match self.mutation_application {
                MutationApplication::None => {
                    // No mutation, do nothing
                }
                MutationApplication::GlobalBestOnly => {
                    // Strategy 1: Mutate only the global best particle
                    let mutated_position = self.apply_mutation(&best_particle.position);
                    let mutated_cost = cost_of(problem, &mutated_position)?;

                    if mutated_cost < best_cost {
                        best_particle.position = mutated_position.clone();
                        best_particle.best_position = mutated_position;
                        best_particle.cost = mutated_cost;
                        best_particle.best_cost = mutated_cost;
                        best_cost = mutated_cost;
                    }
                }
                MutationApplication::AllParticles => {
                    // Strategy 2: Mutate all particles with given probability
                    let mutated_positions: Vec<P> = particles
                        .iter()
                        .map(|p| self.apply_mutation(&p.position))
                        .collect();
                    let mutated_costs = costs_of(problem, &mutated_positions)?;

                    for ((particle, mutated_pos), mutated_cost) in particles
                        .iter_mut()
                        .zip(mutated_positions.into_iter())
                        .zip(mutated_costs.into_iter())
                    {
                        // Only update if mutation improved the cost
                        if mutated_cost < particle.cost {
                            particle.position = mutated_pos.clone();
                            particle.cost = mutated_cost;

                            // Update personal best if improved
                            if mutated_cost < particle.best_cost {
                                particle.best_position = mutated_pos.clone();
                                particle.best_cost = mutated_cost;
                            }

                            // Update global best if improved
                            if mutated_cost < best_cost {
                                best_particle.position = mutated_pos.clone();
                                best_particle.best_position = mutated_pos;
                                best_particle.cost = mutated_cost;
                                best_particle.best_cost = mutated_cost;
                                best_cost = mutated_cost;
                            }
                        }
                    }
                }
                MutationApplication::BelowAverage => {
                    // Strategy 3: Mutate only particles with below-average fitness.
                    // The average is over the finite costs, so that a particle with a cost of
                    // `+∞`, such as a NaN one, has below-average fitness. With no finite cost,
                    // no particle has.
                    let (sum, count) = particles
                        .iter()
                        .map(|p| p.cost)
                        .filter(|c| c.is_finite())
                        .fold((float!(0.0), 0usize), |(sum, count), c| {
                            (sum + c, count + 1)
                        });
                    let average_cost: F = if count > 0 {
                        sum / F::from_usize(count).unwrap()
                    } else {
                        F::infinity()
                    };

                    let mut mutated_positions = Vec::new();
                    let mut indices_to_mutate = Vec::new();

                    for (idx, particle) in particles.iter().enumerate() {
                        if particle.cost > average_cost {
                            mutated_positions.push(self.apply_mutation(&particle.position));
                            indices_to_mutate.push(idx);
                        }
                    }

                    if !mutated_positions.is_empty() {
                        let mutated_costs = costs_of(problem, &mutated_positions)?;

                        for (mutated_pos, mutated_cost) in
                            mutated_positions.into_iter().zip(mutated_costs.into_iter())
                        {
                            let idx = indices_to_mutate.remove(0);
                            let particle = &mut particles[idx];

                            // Only update if mutation improved the cost
                            if mutated_cost < particle.cost {
                                particle.position = mutated_pos.clone();
                                particle.cost = mutated_cost;

                                // Update personal best if improved
                                if mutated_cost < particle.best_cost {
                                    particle.best_position = mutated_pos.clone();
                                    particle.best_cost = mutated_cost;
                                }

                                // Update global best if improved
                                if mutated_cost < best_cost {
                                    best_particle.position = mutated_pos.clone();
                                    best_particle.best_position = mutated_pos;
                                    best_particle.cost = mutated_cost;
                                    best_particle.best_cost = mutated_cost;
                                    best_cost = mutated_cost;
                                }
                            }
                        }
                    }
                }
            }
        }

        self.record_best_cost(best_cost);

        Ok((
            state
                .individual(best_particle)
                .cost(best_cost)
                .population(particles),
            None,
        ))
    }

    fn terminate(&mut self, state: &PopulationState<Particle<P, F>, F>) -> TerminationStatus {
        if self.improvement_converged() || self.radius_converged(state) {
            return TerminationStatus::Terminated(TerminationReason::SolverConverged);
        }
        TerminationStatus::NotTerminated
    }
}

/// The cost with NaN as `+∞`, the worst cost
///
/// The swarm passes every cost through it, so that it sorts, picks the best and compares
/// particles on numbers only.
fn worst_if_nan<F: ArgminFloat>(cost: F) -> F {
    if cost.is_nan() {
        F::infinity()
    } else {
        cost
    }
}

/// The cost of a position, with NaN as `+∞`
fn cost_of<O, P, F>(problem: &mut Problem<O>, position: &P) -> Result<F, Error>
where
    O: CostFunction<Param = P, Output = F>,
    F: ArgminFloat,
{
    problem.cost(position).map(worst_if_nan)
}

/// The costs of the positions, with NaN as `+∞`
fn costs_of<O, P, Q, F>(problem: &mut Problem<O>, positions: &[Q]) -> Result<Vec<F>, Error>
where
    O: CostFunction<Param = P, Output = F> + SyncAlias,
    Q: std::borrow::Borrow<P> + SyncAlias,
    F: ArgminFloat,
{
    Ok(problem
        .bulk_cost(positions)?
        .into_iter()
        .map(worst_if_nan)
        .collect())
}

/// A single particle
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde1", derive(Serialize, Deserialize))]
pub struct Particle<T, F> {
    /// Position of particle
    pub position: T,
    /// Velocity of particle
    velocity: T,
    /// Cost of particle
    pub cost: F,
    /// Best position of particle so far
    best_position: T,
    /// Best cost of particle so far
    best_cost: F,
}

impl<T, F> Particle<T, F>
where
    T: Clone,
    F: ArgminFloat,
{
    /// Create a new particle with a given position, cost and velocity.
    ///
    /// # Example
    ///
    /// ```
    /// # use argmin::solver::particleswarm::Particle;
    /// let particle: Particle<Vec<f64>, f64> = Particle::new(vec![0.0, 1.4], 12.0, vec![0.1, 0.5]);
    /// ```
    pub fn new(position: T, cost: F, velocity: T) -> Particle<T, F> {
        Particle {
            position: position.clone(),
            velocity,
            cost,
            best_position: position,
            best_cost: cost,
        }
    }
}

/// A particle borrows as its position, so that a solver that reads the best individual of a
/// [`PopulationState`] as a parameter vector, such as
/// [`AugmentedLagrangian`](`crate::solver::augmentedlagrangian::AugmentedLagrangian`), can run
/// [`ParticleSwarm`] as its inner solver.
///
/// # Example
///
/// ```
/// # use argmin::solver::particleswarm::Particle;
/// use std::borrow::Borrow;
///
/// let particle: Particle<Vec<f64>, f64> = Particle::new(vec![0.0, 1.4], 12.0, vec![0.1, 0.5]);
/// let position: &Vec<f64> = particle.borrow();
/// assert_eq!(position, &vec![0.0, 1.4]);
/// ```
impl<T, F> std::borrow::Borrow<T> for Particle<T, F> {
    fn borrow(&self) -> &T {
        &self.position
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{test_utils::TestProblem, ArgminError, State};
    use approx::assert_relative_eq;

    test_trait_impl!(
        particleswarm,
        ParticleSwarm<Vec<f64>, f64, rand_xoshiro::Xoshiro256PlusPlus>
    );

    #[test]
    fn test_new() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let pso: ParticleSwarm<_, f64, rand::rngs::StdRng> =
            ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40);
        let ParticleSwarm {
            inertia_strategy,
            acceleration_strategy,
            bounds,
            num_particles,
            ..
        } = pso;

        // Check default inertia strategy
        match inertia_strategy {
            InertiaWeightStrategy::Constant(weight) => {
                assert_relative_eq!(
                    weight,
                    (1.0f64 / (2.0 * 2.0f64.ln())),
                    epsilon = f64::EPSILON
                );
            }
            _ => panic!("Expected Constant inertia strategy"),
        }

        // Check default acceleration strategy
        match acceleration_strategy {
            AccelerationCoefficientStrategy::Constant { cognitive, social } => {
                assert_relative_eq!(cognitive, (0.5f64 + 2.0f64.ln()), epsilon = f64::EPSILON);
                assert_relative_eq!(social, (0.5f64 + 2.0f64.ln()), epsilon = f64::EPSILON);
            }
            _ => panic!("Expected Constant acceleration strategy"),
        }

        assert_eq!(lower_bound[0].to_ne_bytes(), bounds.0[0].to_ne_bytes());
        assert_eq!(lower_bound[1].to_ne_bytes(), bounds.0[1].to_ne_bytes());
        assert_eq!(upper_bound[0].to_ne_bytes(), bounds.1[0].to_ne_bytes());
        assert_eq!(upper_bound[1].to_ne_bytes(), bounds.1[1].to_ne_bytes());
        assert_eq!(num_particles, 40);
    }

    #[test]
    fn test_with_inertia_factor() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        for inertia in [0.0, f64::EPSILON, 0.5, 1.0, 1.2, 3.0] {
            let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
                .with_inertia_factor(inertia);
            assert!(res.is_ok());
            match res.unwrap().inertia_strategy {
                InertiaWeightStrategy::Constant(weight) => {
                    assert_eq!(weight.to_ne_bytes(), inertia.to_ne_bytes());
                }
                _ => panic!("Expected Constant inertia strategy"),
            }
        }

        for inertia in [-f64::EPSILON, -0.5, -1.0, -1.2, -3.0] {
            let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
                .with_inertia_factor(inertia);
            assert_error!(
                res,
                ArgminError,
                concat!(
                    "Invalid parameter: \"`ParticleSwarm`: ",
                    "inertia factor must be >=0.\""
                )
            );
        }
    }

    #[test]
    fn test_with_cognitive_factor() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        for cognitive in [0.0, f64::EPSILON, 0.5, 1.0, 1.2, 3.0] {
            let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
                .with_cognitive_factor(cognitive);
            assert!(res.is_ok());
            match res.unwrap().acceleration_strategy {
                AccelerationCoefficientStrategy::Constant { cognitive: c, .. } => {
                    assert_eq!(c.to_ne_bytes(), cognitive.to_ne_bytes());
                }
                _ => panic!("Expected Constant acceleration strategy"),
            }
        }

        for cognitive in [-f64::EPSILON, -0.5, -1.0, -1.2, -3.0] {
            let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
                .with_cognitive_factor(cognitive);
            assert_error!(
                res,
                ArgminError,
                concat!(
                    "Invalid parameter: \"`ParticleSwarm`: ",
                    "cognitive factor must be >=0.\""
                )
            );
        }
    }

    #[test]
    fn test_with_social_factor() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        for social in [0.0, f64::EPSILON, 0.5, 1.0, 1.2, 3.0] {
            let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
                .with_social_factor(social);
            assert!(res.is_ok());
            match res.unwrap().acceleration_strategy {
                AccelerationCoefficientStrategy::Constant { social: s, .. } => {
                    assert_eq!(s.to_ne_bytes(), social.to_ne_bytes());
                }
                _ => panic!("Expected Constant acceleration strategy"),
            }
        }

        for social in [-f64::EPSILON, -0.5, -1.0, -1.2, -3.0] {
            let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
                .with_social_factor(social);
            assert_error!(
                res,
                ArgminError,
                concat!(
                    "Invalid parameter: \"`ParticleSwarm`: ",
                    "social factor must be >=0.\""
                )
            );
        }
    }

    #[test]
    fn test_with_tvac() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        // Test valid parameters
        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_tvac(2.5, 0.5, 0.5, 2.5, 1000);
        assert!(res.is_ok());
        let pso = res.unwrap();

        // Verify strategy type and values
        match pso.acceleration_strategy {
            AccelerationCoefficientStrategy::TimeVarying {
                c1_initial,
                c1_final,
                c2_initial,
                c2_final,
            } => {
                assert_eq!(c1_initial.to_ne_bytes(), 2.5f64.to_ne_bytes());
                assert_eq!(c1_final.to_ne_bytes(), 0.5f64.to_ne_bytes());
                assert_eq!(c2_initial.to_ne_bytes(), 0.5f64.to_ne_bytes());
                assert_eq!(c2_final.to_ne_bytes(), 2.5f64.to_ne_bytes());
            }
            _ => panic!("Expected TimeVarying acceleration strategy"),
        }
        assert_eq!(pso.max_iterations, 1000);

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_tvac(0.0, 0.0, 0.0, 0.0, 500);
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_tvac(-1.0, 0.5, 0.5, 2.5, 1000);
        assert!(res.is_err());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_tvac(2.5, -0.5, 0.5, 2.5, 1000);
        assert!(res.is_err());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_tvac(2.5, 0.5, -0.5, 2.5, 1000);
        assert!(res.is_err());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_tvac(2.5, 0.5, 0.5, -2.5, 1000);
        assert!(res.is_err());
    }

    #[test]
    fn test_with_velocity_clamping() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_velocity_clamping(0.2);
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_velocity_clamping(1.0);
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_velocity_clamping(0.0);
        assert!(res.is_err());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_velocity_clamping(1.5);
        assert!(res.is_err());
    }

    #[test]
    fn test_with_initialization_strategy() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        let pso: ParticleSwarm<_, f64, _> =
            ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40);
        assert_eq!(
            pso.initialization_strategy,
            InitializationStrategy::UniformRandom
        );

        let pso: ParticleSwarm<_, f64, _> =
            ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
                .with_initialization_strategy(InitializationStrategy::LatinHypercube);
        assert_eq!(
            pso.initialization_strategy,
            InitializationStrategy::LatinHypercube
        );

        let pso: ParticleSwarm<_, f64, _> = ParticleSwarm::new((lower_bound, upper_bound), 40)
            .with_initialization_strategy(InitializationStrategy::OppositionBased);
        assert_eq!(
            pso.initialization_strategy,
            InitializationStrategy::OppositionBased
        );
    }

    #[test]
    fn test_with_mutation() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40).with_mutation(
            MutationStrategy::Gaussian(0.1),
            0.05,
            MutationApplication::GlobalBestOnly,
        );
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40).with_mutation(
            MutationStrategy::Cauchy(0.1),
            0.05,
            MutationApplication::AllParticles,
        );
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40).with_mutation(
            MutationStrategy::Gaussian(0.1),
            0.05,
            MutationApplication::BelowAverage,
        );
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40).with_mutation(
            MutationStrategy::Cauchy(0.1),
            0.05,
            MutationApplication::None,
        );
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40).with_mutation(
            MutationStrategy::Cauchy(0.1),
            1.5,
            MutationApplication::GlobalBestOnly,
        );
        assert!(res.is_err());
    }

    #[test]
    fn test_with_chaotic_inertia() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_chaotic_inertia(0.4, 0.9);
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_chaotic_inertia(0.9, 0.4);
        assert!(res.is_err());
    }

    #[test]
    fn test_with_velocity_mutation() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_velocity_mutation(0.001);
        assert!(res.is_ok());

        let res = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
            .with_velocity_mutation(-0.1);
        assert!(res.is_err());
    }

    #[test]
    fn test_mutation_application_strategies() {
        struct PsoProblem {
            counter: std::sync::Arc<std::sync::Mutex<usize>>,
        }

        impl CostFunction for PsoProblem {
            type Param = Vec<f64>;
            type Output = f64;

            fn cost(&self, param: &Self::Param) -> Result<Self::Output, Error> {
                *self.counter.lock().unwrap() += 1;
                Ok(param.iter().map(|x| x * x).sum())
            }
        }

        let lower_bound: Vec<f64> = vec![-5.0, -5.0];
        let upper_bound: Vec<f64> = vec![5.0, 5.0];

        // Test GlobalBestOnly strategy
        let mut pso_global_best =
            ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 20)
                .with_mutation(
                    MutationStrategy::Gaussian(0.1),
                    1.0, // Always mutate for testing
                    MutationApplication::GlobalBestOnly,
                )
                .unwrap();

        let mut problem_global_best = Problem::new(PsoProblem {
            counter: std::sync::Arc::new(std::sync::Mutex::new(0)),
        });

        let state_global_best: PopulationState<Particle<Vec<f64>, f64>, f64> =
            PopulationState::new();
        let (mut state_global_best, _) = pso_global_best
            .init(&mut problem_global_best, state_global_best)
            .unwrap();

        for _ in 0..5 {
            (state_global_best, _) = pso_global_best
                .next_iter(&mut problem_global_best, state_global_best)
                .unwrap();
        }

        // Test AllParticles strategy
        let mut pso_all_particles =
            ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 20)
                .with_mutation(
                    MutationStrategy::Gaussian(0.1),
                    1.0, // Always mutate for testing
                    MutationApplication::AllParticles,
                )
                .unwrap();

        let mut problem_all_particles = Problem::new(PsoProblem {
            counter: std::sync::Arc::new(std::sync::Mutex::new(0)),
        });

        let state_all_particles: PopulationState<Particle<Vec<f64>, f64>, f64> =
            PopulationState::new();
        let (mut state_all_particles, _) = pso_all_particles
            .init(&mut problem_all_particles, state_all_particles)
            .unwrap();

        for _ in 0..5 {
            (state_all_particles, _) = pso_all_particles
                .next_iter(&mut problem_all_particles, state_all_particles)
                .unwrap();
        }

        // Test BelowAverage strategy
        let mut pso_below_avg = ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 20)
            .with_mutation(
                MutationStrategy::Gaussian(0.1),
                1.0, // Always mutate for testing
                MutationApplication::BelowAverage,
            )
            .unwrap();

        let mut problem_below_avg = Problem::new(PsoProblem {
            counter: std::sync::Arc::new(std::sync::Mutex::new(0)),
        });

        let state_below_avg: PopulationState<Particle<Vec<f64>, f64>, f64> = PopulationState::new();
        let (mut state_below_avg, _) = pso_below_avg
            .init(&mut problem_below_avg, state_below_avg)
            .unwrap();

        for _ in 0..5 {
            (state_below_avg, _) = pso_below_avg
                .next_iter(&mut problem_below_avg, state_below_avg)
                .unwrap();
        }

        // All strategies should have valid populations and costs
        assert!(state_global_best.get_population().is_some());
        assert!(state_all_particles.get_population().is_some());
        assert!(state_below_avg.get_population().is_some());

        assert!(state_global_best.get_cost() >= 0.0);
        assert!(state_all_particles.get_cost() >= 0.0);
        assert!(state_below_avg.get_cost() >= 0.0);
    }

    #[test]
    fn test_initialize_positions_and_velocities() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let num_particles = 100;
        let mut pso: ParticleSwarm<_, f64, _> =
            ParticleSwarm::new((lower_bound, upper_bound), num_particles);

        let (positions, velocities) = pso.initialize_positions_and_velocities();
        assert_eq!(positions.len(), num_particles);
        assert_eq!(velocities.len(), num_particles);

        for pos in positions {
            for elem in pos {
                assert!(elem <= 1.0f64);
                assert!(elem >= -1.0f64);
            }
        }

        for velo in velocities {
            for elem in velo {
                assert!(elem <= 2.0f64);
                assert!(elem >= -2.0f64);
            }
        }
    }

    #[test]
    fn test_initialize_particles() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let num_particles = 10;
        let mut pso: ParticleSwarm<_, f64, _> =
            ParticleSwarm::new((lower_bound, upper_bound), num_particles);

        struct PsoProblem {
            counter: std::sync::Arc<std::sync::Mutex<usize>>,
            values: [f64; 10],
        }

        impl CostFunction for PsoProblem {
            type Param = Vec<f64>;
            type Output = f64;

            fn cost(&self, _param: &Self::Param) -> Result<Self::Output, Error> {
                let mut counter = self.counter.lock().unwrap();
                let cost = self.values[*counter];
                *counter += 1;
                Ok(cost)
            }
        }

        let mut values = [1.0, 4.0, 10.0, 2.0, -3.0, 8.0, 4.4, 8.1, 6.4, 4.5];

        let mut problem = Problem::new(PsoProblem {
            counter: std::sync::Arc::new(std::sync::Mutex::new(0)),
            values,
        });

        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let particles = pso.initialize_particles(&mut problem).unwrap();
        assert_eq!(particles.len(), num_particles);

        // at least assure that they are ordered correctly and have the correct cost.
        for (particle, cost) in particles.iter().zip(values.iter()) {
            assert_eq!(particle.cost.to_ne_bytes(), cost.to_ne_bytes());
        }
    }

    #[test]
    fn test_particle_new() {
        let init_position = vec![0.2, 3.0];
        let init_cost = 12.0;
        let init_velocity = vec![1.2, -1.3];

        let particle: Particle<Vec<f64>, f64> =
            Particle::new(init_position.clone(), init_cost, init_velocity.clone());
        let Particle {
            position,
            velocity,
            cost,
            best_position,
            best_cost,
        } = particle;

        assert_eq!(init_position, position);
        assert_eq!(init_position, best_position);
        assert_eq!(init_cost.to_ne_bytes(), cost.to_ne_bytes());
        assert_eq!(init_cost.to_ne_bytes(), best_cost.to_ne_bytes());
        assert_eq!(init_velocity, velocity);
    }

    #[test]
    fn test_init_provided_population_wrong_size() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let mut pso: ParticleSwarm<_, f64, _> = ParticleSwarm::new((lower_bound, upper_bound), 40);
        let state: PopulationState<Particle<Vec<f64>, f64>, f64> = PopulationState::new()
            .population(vec![Particle::new(vec![1.0, 2.0], 12.0, vec![0.1, 0.3])]);
        let res = pso.init(&mut Problem::new(TestProblem::new()), state);
        assert_error!(
            res,
            ArgminError,
            concat!(
                "Invalid parameter: \"`ParticleSwarm`: ",
                "Provided list of particles is of length 1, expected 40\"",
            )
        );
    }

    #[test]
    fn an_infinite_bound_is_an_error() {
        let lower = "Invalid parameter: \"`ParticleSwarm`: the lower bound is not finite\"";
        let upper = "Invalid parameter: \"`ParticleSwarm`: the upper bound is not finite\"";
        let apart = concat!(
            "Invalid parameter: \"`ParticleSwarm`: the bounds are too far apart. ",
            "Twice the distance between them is not finite\""
        );
        let cases = [
            (vec![0.0], vec![f64::INFINITY], upper),
            (vec![f64::NEG_INFINITY, 0.0], vec![1.0, 1.0], lower),
            (vec![f64::NAN], vec![1.0], lower),
            (vec![0.0, 0.0], vec![1.0, f64::NAN], upper),
            (vec![f64::NEG_INFINITY], vec![f64::INFINITY], lower),
            (vec![-1e308], vec![1e308], apart),
            (vec![0.0, 0.0], vec![1.0, 1.7e308], apart),
        ];
        for (lower, upper, message) in cases {
            let mut pso: ParticleSwarm<_, f64, _> = ParticleSwarm::new((lower, upper), 4);
            let state: PopulationState<Particle<Vec<f64>, f64>, f64> = PopulationState::new();
            let res = pso.init(&mut Problem::new(TestProblem::new()), state);
            assert_error!(res, ArgminError, message);
        }
    }

    #[test]
    fn test_init_provided_population_correct_size() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let particle_a = Particle::new(vec![1.0, 2.0], 12.0, vec![0.1, 0.3]);
        let particle_b = Particle::new(vec![2.0, 3.0], 10.0, vec![0.2, 0.4]);
        let mut pso: ParticleSwarm<_, f64, _> = ParticleSwarm::new((lower_bound, upper_bound), 2);
        let state: PopulationState<Particle<Vec<f64>, f64>, f64> =
            PopulationState::new().population(vec![particle_a.clone(), particle_b.clone()]);
        let res = pso.init(&mut Problem::new(TestProblem::new()), state);
        assert!(res.is_ok());
        let (mut state, kv) = res.unwrap();
        assert!(kv.is_none());
        assert_eq!(*state.get_param().unwrap(), particle_b);
        let population = state.take_population().unwrap();
        // assert that it was sorted!
        assert_eq!(population[0], particle_b);
        assert_eq!(population[1], particle_a);
    }

    #[test]
    fn test_init_random_population() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let mut pso: ParticleSwarm<_, f64, _> = ParticleSwarm::new((lower_bound, upper_bound), 40);
        let state: PopulationState<Particle<Vec<f64>, f64>, f64> = PopulationState::new();
        let res = pso.init(&mut Problem::new(TestProblem::new()), state);
        assert!(res.is_ok());
        let (mut state, kv) = res.unwrap();
        assert!(kv.is_none());
        assert!(state.get_param().is_some());
        let population = state.take_population().unwrap();
        assert_eq!(population.len(), 40);
    }

    #[test]
    fn test_next_iter() {
        struct PsoProblem {
            counter: std::sync::Mutex<usize>,
            values: [f64; 10],
        }

        impl CostFunction for PsoProblem {
            type Param = Vec<f64>;
            type Output = f64;

            fn cost(&self, _param: &Self::Param) -> Result<Self::Output, Error> {
                let cost = self.values[*self.counter.lock().unwrap() % 10];
                *self.counter.lock().unwrap() += 1;
                Ok(cost)
            }
        }

        let values = [1.0, 4.0, 10.0, 2.0, -3.0, 8.0, 4.4, 8.1, 6.4, 4.4];

        let mut problem = Problem::new(PsoProblem {
            counter: std::sync::Mutex::new(0),
            values,
        });

        // setup
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let mut pso: ParticleSwarm<_, f64, _> = ParticleSwarm::new((lower_bound, upper_bound), 100);
        let state: PopulationState<Particle<Vec<f64>, f64>, f64> = PopulationState::new();

        // init
        let (mut state, _) = pso.init(&mut problem, state).unwrap();

        // next_iter
        for _ in 0..200 {
            (state, _) = pso.next_iter(&mut problem, state).unwrap();
            let population = state.get_population().unwrap();
            assert_eq!(population.len(), 100);
            for particle in population {
                for x in particle.position.iter() {
                    assert!(*x <= 1.0);
                    assert!(*x >= -1.0);
                }
            }
            assert_eq!(state.get_cost().to_ne_bytes(), (-3.0f64).to_ne_bytes());
        }
    }
    /// The sphere function `Σ xᵢ²`, with its minimum 0 at the origin.
    struct Sphere {}

    impl CostFunction for Sphere {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, p: &Self::Param) -> Result<Self::Output, Error> {
            Ok(p.iter().map(|x| x * x).sum())
        }
    }

    type SeededSwarm = ParticleSwarm<Vec<f64>, f64, rand_xoshiro::Xoshiro256PlusPlus>;

    /// A swarm of 20 particles in `[-5, 5]²` with a fixed seed.
    fn seeded_swarm() -> SeededSwarm {
        use rand::SeedableRng;
        ParticleSwarm::new((vec![-5.0, -5.0], vec![5.0, 5.0]), 20)
            .with_rng_generator(rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(42))
    }

    fn run(pso: SeededSwarm, max_iters: u64) -> PopulationState<Particle<Vec<f64>, f64>, f64> {
        crate::core::Executor::new(Sphere {}, pso)
            .configure(|state| state.max_iters(max_iters))
            .run()
            .unwrap()
            .state()
            .clone()
    }

    #[test]
    fn test_improvement_stop_converges_on_the_sphere() {
        let pso = seeded_swarm()
            .with_improvement_stop(25, 1e-12, 0.0)
            .unwrap();

        let state = run(pso, 1000);

        assert_eq!(
            state.get_termination_reason(),
            Some(&TerminationReason::SolverConverged)
        );
        assert!(state.get_iter() < 1000);
        assert!(state.get_best_cost() < 1e-10);
        let best = &state.get_best_param().unwrap().position;
        assert!(best.iter().all(|x| x.abs() < 1e-4));
    }

    #[test]
    fn test_radius_stop_converges_on_the_sphere() {
        let pso = seeded_swarm().with_radius_stop(1e-6).unwrap();

        let state = run(pso, 1000);

        assert_eq!(
            state.get_termination_reason(),
            Some(&TerminationReason::SolverConverged)
        );
        assert!(state.get_iter() < 1000);
        // Every particle is within 1e-6 of the size of the box from the best position.
        let best = &state.get_best_param().unwrap().position;
        let box_size = (2.0f64 * 10.0f64.powi(2)).sqrt();
        for particle in state.get_population().unwrap() {
            let distance = particle.position.sub(best).l2_norm();
            assert!(distance <= 1e-6 * box_size);
        }
        assert!(best.iter().all(|x| x.abs() < 1e-4));
    }

    #[test]
    fn the_radius_stop_does_not_overflow_with_wide_bounds() {
        use rand::SeedableRng;
        // The L2 norm of the box of these bounds overflows, so before the scaling every
        // radius was within `tol` times an infinite box.
        let pso = ParticleSwarm::new((vec![-1e200, -1e200], vec![1e200, 1e200]), 20)
            .with_rng_generator(rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(42))
            .with_radius_stop(1e-3)
            .unwrap();

        let state = run(pso, 5);

        assert_eq!(
            state.get_termination_reason(),
            Some(&TerminationReason::MaxItersReached)
        );
        assert_eq!(state.get_iter(), 5);
    }

    #[test]
    fn the_radius_stop_keeps_a_small_radius_in_a_wide_box() {
        // The box has the norm 2.8e154, which overflows when squared, and the radius is
        // 5e-10 of it. Scaled by the smallest positive float alone, the radius squares to 0.
        let particle = |x: f64| Particle::new(vec![x, x], 0.0, vec![0.0, 0.0]);
        let state: PopulationState<Particle<Vec<f64>, f64>, f64> = PopulationState::new()
            .individual(particle(0.0))
            .population(vec![particle(0.0), particle(1e145)]);
        let swarm = |tol: f64| {
            ParticleSwarm::<_, f64, _>::new((vec![-1e154, -1e154], vec![1e154, 1e154]), 2)
                .with_radius_stop(tol)
                .unwrap()
        };

        assert!(!swarm(1e-10).radius_converged(&state));
        assert!(swarm(1e-9).radius_converged(&state));
    }

    #[test]
    fn test_no_stop_rule_keeps_the_draws_of_a_seed() {
        // The values of a run of the solver before the stop rules existed.
        let state = run(seeded_swarm(), 100);

        assert_eq!(
            state.get_termination_reason(),
            Some(&TerminationReason::MaxItersReached)
        );
        assert_eq!(
            state.get_best_param().unwrap().position,
            vec![2.575009690058768e-7, -9.28136724724378e-7]
        );
        assert_eq!(
            state.get_best_cost().to_ne_bytes(),
            9.277445288210613e-13f64.to_ne_bytes()
        );
        assert_eq!(
            state.get_population().unwrap()[0].position,
            vec![1.8787607633398667e-6, -4.1446581531431926e-5]
        );
    }

    #[test]
    fn test_stop_rules_that_do_not_hold_keep_the_draws_of_a_seed() {
        let pso = seeded_swarm()
            .with_improvement_stop(1000, 0.0, 0.0)
            .unwrap()
            .with_radius_stop(0.0)
            .unwrap();

        let with_rules = run(pso, 100);
        let without_rules = run(seeded_swarm(), 100);

        assert_eq!(
            with_rules.get_termination_reason(),
            Some(&TerminationReason::MaxItersReached)
        );
        assert_eq!(with_rules.get_best_param(), without_rules.get_best_param());
        assert_eq!(with_rules.get_population(), without_rules.get_population());
    }

    #[test]
    fn test_with_improvement_stop() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let pso = || -> ParticleSwarm<Vec<f64>, f64, _> {
            ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
        };

        let res = pso().with_improvement_stop(5, 1e-8, 1e-6).unwrap();
        assert_eq!(
            res.improvement_stop,
            Some(ImprovementStop {
                window: 5,
                tol_abs: 1e-8,
                tol_rel: 1e-6
            })
        );
        assert!(pso().with_improvement_stop(1, 0.0, 0.0).is_ok());

        assert_error!(
            pso().with_improvement_stop(0, 1e-8, 1e-6),
            ArgminError,
            "Invalid parameter: \"`ParticleSwarm`: improvement stop `window` must be > 0.\""
        );
        assert_error!(
            pso().with_improvement_stop(5, -1e-8, 1e-6),
            ArgminError,
            "Invalid parameter: \"`ParticleSwarm`: improvement stop `tol_abs` must be >= 0.\""
        );
        assert_error!(
            pso().with_improvement_stop(5, 1e-8, -1e-6),
            ArgminError,
            "Invalid parameter: \"`ParticleSwarm`: improvement stop `tol_rel` must be >= 0.\""
        );
        assert_error!(
            pso().with_improvement_stop(5, f64::NAN, 1e-6),
            ArgminError,
            "Invalid parameter: \"`ParticleSwarm`: improvement stop `tol_abs` must be >= 0.\""
        );
    }

    #[test]
    fn test_with_radius_stop() {
        let lower_bound: Vec<f64> = vec![-1.0, -1.0];
        let upper_bound: Vec<f64> = vec![1.0, 1.0];
        let pso = || -> ParticleSwarm<Vec<f64>, f64, _> {
            ParticleSwarm::new((lower_bound.clone(), upper_bound.clone()), 40)
        };

        let res = pso().with_radius_stop(1e-6).unwrap();
        assert_eq!(res.radius_stop, Some(1e-6));
        assert!(pso().with_radius_stop(0.0).is_ok());

        for tol in [-1e-6, f64::NAN] {
            assert_error!(
                pso().with_radius_stop(tol),
                ArgminError,
                "Invalid parameter: \"`ParticleSwarm`: radius stop `tol` must be >= 0.\""
            );
        }
    }

    #[test]
    fn test_new_has_no_stop_rule() {
        let pso: ParticleSwarm<Vec<f64>, f64, _> = ParticleSwarm::new((vec![-1.0], vec![1.0]), 40);
        assert!(pso.improvement_stop.is_none());
        assert!(pso.radius_stop.is_none());
    }

    /// `(x - 0.7)²` on `[0, 1]`, NaN below 0.5
    struct NanBelowHalf {}

    impl CostFunction for NanBelowHalf {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, p: &Self::Param) -> Result<Self::Output, Error> {
            if p[0] < 0.5 {
                Ok(f64::NAN)
            } else {
                Ok((p[0] - 0.7).powi(2))
            }
        }
    }

    /// A swarm of 10 particles in `[0, 1]` with the given seed.
    fn seeded_unit_swarm(seed: u64) -> SeededSwarm {
        use rand::SeedableRng;
        ParticleSwarm::new((vec![0.0], vec![1.0]), 10)
            .with_rng_generator(rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed))
    }

    /// Every cost is NaN
    struct AllNan {}

    impl CostFunction for AllNan {
        type Param = Vec<f64>;
        type Output = f64;

        fn cost(&self, _p: &Self::Param) -> Result<Self::Output, Error> {
            Ok(f64::NAN)
        }
    }

    fn run_on<C>(cost: C, pso: SeededSwarm) -> PopulationState<Particle<Vec<f64>, f64>, f64>
    where
        C: CostFunction<Param = Vec<f64>, Output = f64> + SyncAlias,
    {
        crate::core::Executor::new(cost, pso)
            .configure(|state| state.max_iters(100))
            .run()
            .unwrap()
            .state()
            .clone()
    }

    #[test]
    fn test_a_nan_cost_counts_as_the_worst() {
        // Seed 0 puts a particle where the cost is NaN first when NaN does not count as the worst.
        let state = run_on(NanBelowHalf {}, seeded_unit_swarm(0));

        let best = state.get_best_param().unwrap();
        assert!((best.position[0] - 0.7).abs() < 1e-3);
        assert!(!best.cost.is_nan());
        assert!(state.get_best_cost() < 1e-6);
    }

    #[test]
    fn test_a_nan_cost_counts_as_the_worst_for_each_mutation() {
        for application in [
            MutationApplication::GlobalBestOnly,
            MutationApplication::AllParticles,
            MutationApplication::BelowAverage,
        ] {
            let pso = seeded_unit_swarm(0)
                .with_mutation(MutationStrategy::Gaussian(0.1), 0.5, application)
                .unwrap();

            let state = run_on(NanBelowHalf {}, pso);

            let best = state.get_best_param().unwrap();
            assert!((best.position[0] - 0.7).abs() < 1e-3);
            assert!(state.get_population().unwrap()[0].cost < 1e-6);
            for particle in state.get_population().unwrap() {
                assert!(!particle.cost.is_nan());
                assert!(!particle.best_cost.is_nan());
            }
        }
    }

    #[test]
    fn test_a_provided_particle_with_a_nan_cost_counts_as_the_worst() {
        let population = (0..10)
            .map(|i| {
                let cost = if i == 0 { f64::NAN } else { f64::from(i) };
                Particle::new(vec![f64::from(i) / 10.0], cost, vec![0.0])
            })
            .collect();
        let mut pso = seeded_unit_swarm(0);
        let state = PopulationState::new().population(population);

        let (state, _) = pso.init(&mut Problem::new(NanBelowHalf {}), state).unwrap();

        let population = state.get_population().unwrap();
        assert_eq!(population[0].cost.to_ne_bytes(), 1.0f64.to_ne_bytes());
        assert_eq!(
            population[9].cost.to_ne_bytes(),
            f64::INFINITY.to_ne_bytes()
        );
        assert_eq!(
            population[9].best_cost.to_ne_bytes(),
            f64::INFINITY.to_ne_bytes()
        );
    }

    #[test]
    fn test_below_average_mutation_mutates_the_particles_with_a_nan_cost() {
        /// NaN at the even calls among the first 10 and 1 at the others
        struct HalfNan {
            counter: std::sync::Mutex<usize>,
        }

        impl CostFunction for HalfNan {
            type Param = Vec<f64>;
            type Output = f64;

            fn cost(&self, _p: &Self::Param) -> Result<Self::Output, Error> {
                let mut counter = self.counter.lock().unwrap();
                let cost = if *counter < 10 && counter.is_multiple_of(2) {
                    f64::NAN
                } else {
                    1.0
                };
                *counter += 1;
                Ok(cost)
            }
        }

        let population = (0..10)
            .map(|i| Particle::new(vec![f64::from(i) / 10.0], 1.0, vec![0.0]))
            .collect();
        let mut problem = Problem::new(HalfNan {
            counter: std::sync::Mutex::new(0),
        });
        let mut pso = seeded_unit_swarm(0)
            .with_mutation(
                MutationStrategy::Gaussian(0.1),
                1.0,
                MutationApplication::BelowAverage,
            )
            .unwrap();
        let (state, _) = pso
            .init(&mut problem, PopulationState::new().population(population))
            .unwrap();

        pso.next_iter(&mut problem, state).unwrap();

        // 10 moved particles and the 5 with a NaN cost, above the average 1 of the others.
        let calls = *problem.problem.as_ref().unwrap().counter.lock().unwrap();
        assert_eq!(calls, 15);
    }

    #[test]
    fn test_a_run_where_every_cost_is_nan_reports_an_infinite_best_cost() {
        let state = run_on(AllNan {}, seeded_unit_swarm(0));

        assert_eq!(
            state.get_termination_reason(),
            Some(&TerminationReason::MaxItersReached)
        );
        assert_eq!(
            state.get_best_cost().to_ne_bytes(),
            f64::INFINITY.to_ne_bytes()
        );
        assert!(state.get_best_param().is_some());
    }

    #[test]
    fn test_the_improvement_stop_holds_when_every_cost_is_nan() {
        let pso = seeded_unit_swarm(0)
            .with_improvement_stop(5, 0.0, 0.0)
            .unwrap();

        let state = run_on(AllNan {}, pso);

        assert_eq!(
            state.get_termination_reason(),
            Some(&TerminationReason::SolverConverged)
        );
        assert_eq!(state.get_iter(), 5);
        assert_eq!(
            state.get_best_cost().to_ne_bytes(),
            f64::INFINITY.to_ne_bytes()
        );
    }

    type VecSwarm = ParticleSwarm<Vec<f64>, f64, rand::rngs::StdRng>;

    fn seeded_rng() -> rand::rngs::StdRng {
        use rand::SeedableRng;
        rand::rngs::StdRng::seed_from_u64(1729)
    }

    fn lhs_positions(lower: &[f64], upper: &[f64], n: usize) -> Vec<Vec<f64>> {
        let (lower, upper) = (lower.to_vec(), upper.to_vec());
        VecSwarm::latin_hypercube(&mut seeded_rng(), n, &lower, &upper.sub(&lower))
    }

    #[test]
    fn test_latin_hypercube_has_one_position_in_each_interval_of_each_coordinate() {
        let lower = vec![-1.0, 0.0, 10.0, 1e-5];
        let upper = vec![1.0, 8.0, 84.0, 1.0];
        let n = 50;
        let positions = lhs_positions(&lower, &upper, n);
        assert_eq!(positions.len(), n);
        for k in 0..lower.len() {
            let width = (upper[k] - lower[k]) / n as f64;
            let mut intervals: Vec<usize> = positions
                .iter()
                .map(|x| {
                    assert!(x[k] >= lower[k] && x[k] <= upper[k]);
                    (((x[k] - lower[k]) / width).floor() as usize).min(n - 1)
                })
                .collect();
            intervals.sort_unstable();
            assert_eq!(intervals, (0..n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_latin_hypercube_positions_are_not_on_the_diagonal() {
        let lower = vec![0.0, 0.0, 0.0];
        let upper = vec![1.0, 1.0, 1.0];
        let n = 50;
        let positions = lhs_positions(&lower, &upper, n);
        // On the diagonal the coordinates of a position fall in the same interval. With
        // independent permutations that happens for about one position in 2,500.
        let on_diagonal = positions
            .iter()
            .filter(|x| {
                let interval = |v: f64| ((v * n as f64).floor() as usize).min(n - 1);
                interval(x[0]) == interval(x[1]) && interval(x[1]) == interval(x[2])
            })
            .count();
        assert!(on_diagonal <= 1, "{on_diagonal} positions on the diagonal");
        // The coordinates are uncorrelated across the positions.
        let mean = |k: usize| positions.iter().map(|x| x[k]).sum::<f64>() / n as f64;
        let (m0, m1) = (mean(0), mean(1));
        let cov: f64 = positions.iter().map(|x| (x[0] - m0) * (x[1] - m1)).sum();
        let var = |k: usize, m: f64| positions.iter().map(|x| (x[k] - m).powi(2)).sum::<f64>();
        let correlation = cov / (var(0, m0) * var(1, m1)).sqrt();
        assert!(correlation.abs() < 0.5, "correlation {correlation}");
    }

    #[test]
    fn test_latin_hypercube_keeps_a_coordinate_of_zero_width_at_its_bound() {
        let lower = vec![0.0, 3.0];
        let upper = vec![1.0, 3.0];
        for x in lhs_positions(&lower, &upper, 10) {
            assert_eq!(x[1], 3.0);
        }
    }

    #[test]
    fn test_mutation_steps_are_not_parallel_to_the_diagonal() {
        let lower = vec![0.0, 0.0, 0.0];
        let upper = vec![1.0, 2.0, 4.0];
        let range = upper.sub(&lower);
        let mut rng = seeded_rng();
        for _ in 0..20 {
            let step = VecSwarm::mutation_step(&mut rng, &range, 0.3);
            // Parallel to the diagonal the step of every coordinate over its range is the same.
            let ratios: Vec<f64> = step.iter().zip(&range).map(|(s, r)| s / r).collect();
            assert!(ratios.iter().all(|r| r.abs() <= 0.3));
            assert!((ratios[0] - ratios[1]).abs() > 1e-12 || (ratios[1] - ratios[2]).abs() > 1e-12);
        }
    }
}
