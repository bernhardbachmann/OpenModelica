//! `-s=gbode` through the stand-alone GBODE of the crates `gbode` and
//! `gbode_method`, in place of the port of the C implementation in
//! [`crate::gbode`]: an adapter with the interface the driver knows from that
//! port, [`Gbode::step`], [`Gbode::restart`], [`Gbode::stats`],
//! [`Gbode::event_left`] and [`Gbode::root_index`].
//!
//! GBODE integrates and locates the state events; the driver handles them,
//! with the event iteration of the runtime, and restarts the integration, as
//! with the other solvers. The model of the runtime, an [`Ode`], is handed
//! to GBODE as its `ModelFunctions` by [`Bridge`]; its Jacobian comes from
//! forward differences on a colouring of its pattern with the diagonal.
//!
//! The flags: `-gbm` chooses the method among those GBODE has, by
//! `Method::gbm_name`; the default is ESDIRK4 (`esdirk4s7`), as C's
//! `esdirk4` isn't there. Besides `adams`, Adams-Moulton, GBODE has
//! `adamsbashforth` and `bdf`, which C hasn't. `-gbratio=r_1,...,r_L` gives
//! the levels of the multirate stepper, `MultirateStepper`; without it, or
//! with `0` or `1`, GBODE is single rate. `-gbm` then takes a list, the
//! method of each level, level 0 first; a level without one takes the last
//! one given, and `-gbfm` of C is the method of the finer levels after a
//! single `-gbm`. `-gbcoupled`, which C hasn't, refines the states coupled
//! to the fast ones too, `MultirateStepper::with_coupled_states`; it needs
//! the sparsity pattern of the Jacobian. The other `-gb*` flags of the C
//! implementation don't apply.
//!
//! The finer levels of the multirate stepper evaluate the equations of
//! their states only, as C's birate mode: [`Bridge`] selects them on the
//! graph of the dependencies of the equations, `modelData->dag`, which the
//! generated code builds, and evaluates the selection. `-tolerance` is the
//! relative and absolute tolerance, the latter times the nominal value of
//! each state.

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::fmt::Write as _;

use faer::reborrow::ReborrowMut;
use faer::sparse::SparseColMatMut;
use gbode::model::{ModelError, ModelFunctions, SystemInfo};
use gbode::stepper::linear::{LinearSolver, SparseLu};
use gbode::stepper::{self, Advance, Crossing, EventLocator, MultirateStepper, Stepper, StepperError, Tolerances};
use gbode_method::{Method, RkMethod};

use crate::gbode::{GbStats, GbStep};
use crate::{Ode, Result, SOLVER_FAILED_ERR};

/// The methods of `-gbm`, a list for the levels of a multirate stepper,
/// ESDIRK4 by default, and `-gbfm` after a single one.
fn methods_from_flags() -> core::result::Result<Vec<Method>, String> {
    let (gbm, gbfm) = crate::simflags::with_flags(|f| (f.gb_flag("gbm"), f.gb_flag("gbfm")));
    let parse = |name: &str| {
        Method::from_gbm_name(name.trim()).ok_or_else(|| {
            alloc::format!(
                "the stand-alone GBODE has no method {name} yet; it has {}",
                Method::gbm_names().join(", ")
            )
        })
    };
    let mut methods = match gbm.as_deref() {
        None => vec![Method::RungeKutta(RkMethod::Esdirk4_7L2SA)],
        Some(list) => list
            .split(',')
            .map(parse)
            .collect::<core::result::Result<Vec<_>, _>>()?,
    };
    if let (1, Some(fast)) = (methods.len(), gbfm.as_deref()) {
        methods.push(parse(fast)?);
    }
    Ok(methods)
}

/// The shares of `-gbratio`, one per level of the multirate stepper, each
/// between 0 and 1; none without the flag.
fn ratios_from_flags() -> core::result::Result<Vec<f64>, String> {
    let Some(list) = crate::simflags::with_flags(|f| f.gb_flag("gbratio")) else {
        return Ok(Vec::new());
    };
    list.split(',')
        .map(|value| {
            value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|r| (0.0..=1.0).contains(r))
                .ok_or_else(|| {
                    alloc::format!("-gbratio takes numbers between 0 and 1, separated by commas, not {list}")
                })
        })
        .collect()
}

/// The number of levels of refinement of `ratios`: up to the first share
/// that refines nothing, 0 or 1.
fn refinements(ratios: &[f64]) -> usize {
    ratios.iter().take_while(|&&r| r > 0.0 && r < 1.0).count()
}

/// The error of a model that threw inside the catch of [`Bridge::with`].
const MODEL_THREW: &str = "the model threw an error";

/// The model of the runtime during one [`Gbode::step`], `None` between the
/// calls.
type OdeCell = Rc<Cell<Option<*mut (dyn Ode + 'static)>>>;

/// The [`Ode`] of the runtime as the `ModelFunctions` of GBODE. The Ode is
/// borrowed for one [`Gbode::step`] only, so the bridge holds a pointer to it
/// that [`Gbode::step`] sets before and clears after GBODE runs; GBODE calls
/// the model only inside `step`.
struct Bridge {
    /// The Ode of the current call.
    ode: OdeCell,
    /// The sizes, the nominal values and the pattern of the Jacobian.
    info: SystemInfo,
    /// The columns of each colour of the pattern of the Jacobian, with the
    /// diagonal.
    colors: Vec<Vec<usize>>,
    /// The first error of the runtime, which the step returns.
    error: Rc<Cell<Option<&'static str>>>,
    /// The evaluations of $f$, of all states or of selected ones, those of
    /// the forward differences included, shared with [`Gbode`].
    evaluations: Rc<Cell<u64>>,
    /// The evaluation of the selected states.
    selection: Selection,
}

/// The evaluation of the equations of selected states only, for the finer
/// levels of the multirate stepper.
struct Selection {
    /// Whether the model evaluates a selection, with [`Ode::eval_fast`];
    /// otherwise all of $f$ is evaluated and the selected states picked.
    enabled: bool,
    /// The states selected last in the model, by [`Ode::select_fast_states`].
    states: Vec<usize>,
    /// The colouring of the compact pattern of the Jacobian of `states`.
    colors: Vec<Vec<usize>>,
    /// The counts, shared with [`Gbode`] for its statistics.
    counts: Rc<Cell<SelectionCounts>>,
}

/// The evaluations of $f$ for selected states, for the statistics.
#[derive(Clone, Copy, Default)]
struct SelectionCounts {
    /// The evaluations of $f$ for a selection of the states.
    evaluations: u64,
    /// The sum of the numbers of states selected in them.
    states: u64,
}

impl Bridge {
    /// Runs `f` with the Ode of the current call, inside a catch of the
    /// runtime, as C's `gbode_fODE`: a failed assertion or nonlinear system,
    /// which the runtime would throw past GBODE to the driver, comes back as
    /// a model error, and GBODE rejects the step and tries a smaller one.
    fn with<R>(&self, f: impl FnOnce(&mut dyn Ode) -> Result<R>) -> core::result::Result<R, ModelError> {
        let ode = self.ode.get().expect("the Ode of the current step");
        // SAFETY: `Gbode::step` sets the pointer to the Ode it was given for
        // the duration of the call and clears it before it returns; GBODE
        // calls the model only inside that call, through `&mut self` of the
        // stepper, so the Ode lives and isn't borrowed elsewhere meanwhile.
        let ode = unsafe { &mut *ode };
        let caught = ode.catch_begin();
        let result = f(ode);
        let threw = ode.catch_end(caught);
        match result {
            Ok(_) if threw => Err(self.fail(MODEL_THREW)),
            Ok(value) => Ok(value),
            Err(error) => Err(self.fail(error)),
        }
    }

    /// Counts an evaluation of $f$, in the runtime too.
    fn count(&self, ode: &mut dyn Ode) {
        self.evaluations.set(self.evaluations.get() + 1);
        ode.note_call();
    }

    /// Selects `selected` in the model, if it isn't the selection already,
    /// and colours the compact pattern of their Jacobian.
    fn select(&mut self, selected: &[usize]) -> core::result::Result<(), ModelError> {
        if self.selection.states != selected {
            if self.selection.enabled {
                self.with(|ode| {
                    ode.select_fast_states(selected);
                    Ok(())
                })?;
            }
            self.selection.states = selected.to_vec();
            self.selection.colors = gbode::model::colour(&self.info.jacobian_pattern_selected(selected));
        }
        Ok(())
    }

    /// $f$ with the states `y` into `f`: of the selected states only, if
    /// the model can, the others left as they were, else all of it.
    fn eval_selected(&self, t: f64, y: &[f64], f: &mut [f64]) -> core::result::Result<(), ModelError> {
        let mut counts = self.selection.counts.get();
        counts.evaluations += 1;
        counts.states += self.selection.states.len() as u64;
        self.selection.counts.set(counts);
        let enabled = self.selection.enabled;
        self.with(|ode| {
            self.count(ode);
            if enabled {
                ode.eval_fast(t, y, f)
            } else {
                ode.eval(t, y, f)
            }
        })
    }

    /// The error of the runtime as a model error, kept for the step.
    fn fail(&self, error: &'static str) -> ModelError {
        if self.error.get().is_none() {
            self.error.set(Some(error));
        }
        ModelError::Assert
    }
}

impl ModelFunctions for Bridge {
    fn info(&self) -> &SystemInfo {
        &self.info
    }

    fn rhs(&mut self, dy: &mut [f64], t: f64, y: &[f64]) -> core::result::Result<(), ModelError> {
        self.with(|ode| {
            self.count(ode);
            ode.eval(t, y, dy)
        })
    }

    /// Forward differences on the colouring of the pattern, in the context
    /// `JACOBIAN` of the runtime, as C's numerical Jacobian of gbode.
    fn jac(
        &mut self,
        mut jac: SparseColMatMut<'_, usize, f64>,
        t: f64,
        y: &[f64],
        dy: &[f64],
    ) -> core::result::Result<(), ModelError> {
        let pattern = self.info.jacobian_pattern();
        let nominal = self.info.nominal().to_vec();
        let colors = self.colors.clone();
        self.with(|ode| {
            ode.set_context_jacobian();
            let mut shifted = y.to_vec();
            let mut f = vec![0.0; y.len()];
            let root_eps = f64::EPSILON.sqrt();
            let sigma: Vec<f64> = (0..y.len()).map(|j| root_eps * y[j].abs().max(nominal[j])).collect();
            let mut result = Ok(());
            for columns in &colors {
                for &j in columns {
                    shifted[j] = y[j] + sigma[j];
                }
                self.count(ode);
                if let Err(error) = ode.eval(t, &shifted, &mut f) {
                    result = Err(error);
                    break;
                }
                for &j in columns {
                    let range = pattern.col_ptr()[j]..pattern.col_ptr()[j + 1];
                    let values = jac.rb_mut().val_of_col_mut(j);
                    for (value, &i) in values.iter_mut().zip(&pattern.row_idx()[range]) {
                        *value = (f[i] - dy[i]) / sigma[j];
                    }
                    shifted[j] = y[j];
                }
            }
            ode.set_context_algebraic();
            result
        })
    }

    /// The equations of the selected states only, C's `gbode_fODE` with
    /// `evalSelectionFast`.
    fn rhs_selected(
        &mut self,
        dy: &mut [f64],
        t: f64,
        y: &[f64],
        selected: &[usize],
    ) -> core::result::Result<(), ModelError> {
        self.select(selected)?;
        let mut f = vec![0.0; y.len()];
        self.eval_selected(t, y, &mut f)?;
        for (dy, &i) in dy.iter_mut().zip(selected) {
            *dy = f[i];
        }
        Ok(())
    }

    /// Forward differences on the colouring of the compact pattern, with
    /// the equations of the selected states only, in the context
    /// `JACOBIAN` of the runtime.
    fn jac_selected(
        &mut self,
        mut jac: SparseColMatMut<'_, usize, f64>,
        t: f64,
        y: &[f64],
        dy: &[f64],
        selected: &[usize],
    ) -> core::result::Result<(), ModelError> {
        self.select(selected)?;
        let colors = self.selection.colors.clone();
        let root_eps = f64::EPSILON.sqrt();
        let nominal = self.info.nominal();
        let sigma: Vec<f64> = selected
            .iter()
            .map(|&j| root_eps * y[j].abs().max(nominal[j]))
            .collect();
        let mut shifted = y.to_vec();
        let mut f = vec![0.0; y.len()];
        self.with(|ode| {
            ode.set_context_jacobian();
            Ok(())
        })?;
        let mut result = Ok(());
        for columns in &colors {
            for &q in columns {
                shifted[selected[q]] = y[selected[q]] + sigma[q];
            }
            if let Err(error) = self.eval_selected(t, &shifted, &mut f) {
                result = Err(error);
                break;
            }
            for &q in columns {
                let rows = jac.symbolic().row_idx_of_col_raw(q).to_vec();
                let values = jac.rb_mut().val_of_col_mut(q);
                for (value, p) in values.iter_mut().zip(rows) {
                    *value = (f[selected[p]] - dy[p]) / sigma[q];
                }
                shifted[selected[q]] = y[selected[q]];
            }
        }
        let restored = self.with(|ode| {
            ode.set_context_algebraic();
            Ok(())
        });
        result.and(restored)
    }

    fn root(&mut self, zc: &mut [f64], t: f64, y: &[f64]) -> core::result::Result<(), ModelError> {
        if zc.is_empty() {
            return Ok(());
        }
        self.with(|ode| ode.eval_zc(t, y, zc))
    }
}

/// The stepper and its event locator.
struct Integration {
    /// The stepper of the chosen method.
    stepper: Box<dyn Stepper>,
    /// The detection and location of the state events.
    locator: EventLocator,
}

/// `-s=gbode` through the stand-alone GBODE, with the interface of
/// [`crate::gbode::Gbode`] for the driver.
pub struct Gbode {
    /// The number of states.
    n_states: usize,
    /// The number of zero-crossing functions.
    n_zc: usize,
    /// `-tolerance`.
    tol: f64,
    /// The methods of `-gbm`, one per level.
    methods: Vec<Method>,
    /// The shares of `-gbratio`, one per level of refinement.
    ratios: Vec<f64>,
    /// The stop time of the experiment.
    stop_time: f64,
    /// The output interval, which bounds the first guess of the step size.
    step_size: f64,
    /// The nominal values of the states.
    nominals: Vec<f64>,
    /// The model of the current call.
    ode: OdeCell,
    /// The first error of the runtime in the current call.
    error: Rc<Cell<Option<&'static str>>>,
    /// The integration, from the first call on.
    integration: Option<Integration>,
    /// Whether the next call starts anew from its `t` and `y`: after an
    /// event.
    restart: bool,
    /// An event located beyond the target of the call that found it.
    pending: Option<Crossing>,
    /// The left end of the last event and the states there.
    event_left: (f64, Vec<f64>),
    /// The first indicator of the last event.
    root_index: usize,
    /// `-noEquidistantTimeGrid`: return after each accepted step.
    no_grid: bool,
    /// Whether the model evaluates the equations of selected states only:
    /// the graph of their dependencies was built.
    selection: bool,
    /// All evaluations of $f$, see [`Bridge`].
    evaluations: Rc<Cell<u64>>,
    /// The evaluations of $f$ for selected states.
    selection_counts: Rc<Cell<SelectionCounts>>,
}

/// The solver of the linear systems of the Newton iteration of every level:
/// the sparse LU decomposition on the pattern of the model, or, for a model
/// without one (`--generateDynamicJacobian=none`), the default of GBODE, a
/// dense one.
fn linear_solver(has_pattern: bool) -> Option<Box<dyn LinearSolver>> {
    has_pattern.then(|| Box::new(SparseLu::new()) as Box<dyn LinearSolver>)
}

/// Runs faer sequentially while it lives, then as before. The LAPACK backend
/// of the runtime builds faer with its thread pool, whose synchronisation
/// costs far more than the small fronts of the sparse decompositions.
struct Sequential(faer::Par);

impl Sequential {
    fn new() -> Self {
        let before = faer::get_global_parallelism();
        faer::set_global_parallelism(faer::Par::Seq);
        Sequential(before)
    }
}

impl Drop for Sequential {
    fn drop(&mut self) {
        faer::set_global_parallelism(self.0);
    }
}

impl Gbode {
    /// The solver for `n_states` states and `n_zc` zero-crossing functions
    /// with the tolerance `tolerance`; the methods from `-gbm`, the levels
    /// from `-gbratio`. With levels, `eval_dags` builds the graph of the
    /// dependencies of the equations, for the evaluation of the selected
    /// states. The other arguments are those of the port and unused: GBODE
    /// takes the Jacobian from forward differences on the pattern of the
    /// model.
    ///
    /// # Errors
    ///
    /// A method GBODE doesn't have, or a share of `-gbratio` outside
    /// 0 to 1.
    pub fn new(
        n_states: usize,
        tolerance: f64,
        n_zc: usize,
        _jac_colors: usize,
        _sym_jac_available: bool,
        _adj_jac_available: bool,
        eval_dags: &mut dyn FnMut(bool) -> Option<bool>,
    ) -> core::result::Result<Self, String> {
        let methods = methods_from_flags()?;
        let ratios = ratios_from_flags()?;
        let levels = refinements(&ratios);
        if levels == 0 {
            crate::omclog::info!(
                crate::omclog::SOLVER,
                false,
                "Chosen gbode method: {:?} of the stand-alone GBODE",
                methods[0]
            );
        } else {
            crate::omclog::info!(
                crate::omclog::SOLVER,
                false,
                "Chosen gbode methods: {:?} of the stand-alone GBODE, multirate with -gbratio={:?}",
                methods,
                &ratios[..levels]
            );
        }
        let selection = levels > 0 && eval_dags(false) == Some(true);
        if levels > 0 && !selection {
            crate::omclog::info(
                crate::omclog::SOLVER,
                false,
                "the model has no graph of its equations: the finer levels evaluate all of f",
            );
        }
        if methods.len() > levels + 1 {
            crate::omclog::warning(
                crate::omclog::STDOUT,
                false,
                &alloc::format!(
                    "-gbm gives {} methods for {} levels; the others are ignored",
                    methods.len(),
                    levels + 1
                ),
            );
        }
        Ok(Gbode {
            n_states,
            n_zc,
            tol: tolerance,
            methods,
            ratios,
            stop_time: f64::INFINITY,
            step_size: 0.0,
            nominals: vec![1.0; n_states],
            ode: Rc::new(Cell::new(None)),
            error: Rc::new(Cell::new(None)),
            integration: None,
            restart: false,
            pending: None,
            no_grid: crate::simflags::with_flags(|f| f.no_equidistant_grid),
            event_left: (0.0, vec![0.0; n_states]),
            root_index: 0,
            selection,
            evaluations: Rc::new(Cell::new(0)),
            selection_counts: Rc::new(Cell::new(SelectionCounts::default())),
        })
    }

    /// The interval of the experiment and its output interval.
    pub fn set_experiment(&mut self, _start_time: f64, stop_time: f64, step_size: f64) {
        self.stop_time = stop_time;
        self.step_size = step_size;
    }

    /// The nominal values of the states.
    pub fn set_nominals(&mut self, nominals: &[f64]) {
        self.nominals[..nominals.len()].copy_from_slice(nominals);
    }

    /// After an event: the next call starts anew from its `t` and `y`.
    pub fn restart(&mut self) {
        self.restart = true;
        self.pending = None;
    }

    /// The left end of the last event and the states there, C's
    /// `time_left` and `states_left`.
    pub fn event_left(&self) -> (f64, &[f64]) {
        (self.event_left.0, &self.event_left.1)
    }

    /// The first zero-crossing function of the last event.
    pub fn root_index(&self) -> usize {
        self.root_index
    }

    /// The statistics so far; the stepper keeps counting over the restarts.
    /// The evaluations of $f$ are all of them, of all states or of selected
    /// ones, those of the forward differences included.
    /// Logs, to `LOG_STATS`, the evaluations of the selected states of the
    /// multirate stepper.
    pub fn stats(&self) -> GbStats {
        let mut stats = GbStats::default();
        if let Some(integration) = &self.integration {
            let statistics = integration.stepper.statistics();
            stats.steps = statistics.accepted as u64;
            stats.calls_ode = self.evaluations.get();
            stats.calls_jacobian = statistics.jacobians as u64;
            stats.err_test_failures = statistics.error_test_failures() as u64;
            stats.convergence_test_failures = statistics.convergence_test_failures() as u64;
        }
        let counts = self.selection_counts.get();
        if counts.evaluations > 0 {
            let mut message = String::new();
            let _ = write!(
                message,
                "gbode (stand-alone): {} evaluations of f for selected states, on average {:.2} of {}, {}",
                counts.evaluations,
                counts.states as f64 / counts.evaluations as f64,
                self.n_states,
                if self.selection {
                    "with the equations of the selected states only"
                } else {
                    "with all equations"
                }
            );
            crate::omclog::info(crate::omclog::STATS, false, &message);
        }
        stats
    }

    /// The stepper and its locator for `ode`, starting at `t` with `y`.
    fn start(&mut self, ode: &mut dyn Ode, t: f64, y: &[f64]) -> Result<Integration> {
        let n = self.n_states;
        let rows = ode.jac_rows_by_col();
        let mut info = SystemInfo::new(n, self.n_zc).with_nominal(self.nominals.clone());
        if !rows.is_empty() {
            let entries: Vec<(usize, usize)> = rows
                .iter()
                .enumerate()
                .flat_map(|(j, rows)| rows.iter().map(move |&i| (i as usize, j)))
                .collect();
            info = info.with_jacobian_pattern(&entries);
        }
        // The colouring of the runtime is that of its pattern, without the
        // diagonal, which GBODE adds: colour the pattern GBODE has.
        let colors = gbode::model::colour(&info.jacobian_pattern());
        let has_pattern = !info.is_dense();
        let bridge = Bridge {
            ode: Rc::clone(&self.ode),
            info,
            colors,
            error: Rc::clone(&self.error),
            evaluations: Rc::clone(&self.evaluations),
            selection: Selection {
                enabled: self.selection,
                states: Vec::new(),
                colors: Vec::new(),
                counts: Rc::clone(&self.selection_counts),
            },
        };
        let tol = Tolerances {
            rtol: self.tol,
            atol: self.tol,
        };
        let stepper: core::result::Result<Box<dyn Stepper>, StepperError> = if refinements(&self.ratios) == 0 {
            let options = stepper::Options {
                linear_solver: linear_solver(has_pattern),
                ..stepper::Options::default()
            };
            stepper::new(bridge, self.methods[0], t, y, tol, options)
        } else {
            MultirateStepper::with_linear_solver(bridge, &self.methods, &self.ratios, t, y, tol, move |_| {
                linear_solver(has_pattern)
            })
            .map(|stepper| {
                let coupled = crate::simflags::with_flags(|f| f.gb_toggle("gbcoupled"));
                let stepper = if coupled {
                    stepper.with_coupled_states()
                } else {
                    stepper
                };
                Box::new(stepper) as Box<dyn Stepper>
            })
        };
        let mut stepper = stepper.map_err(|error| self.failure(error))?;
        let max_h0 = (self.step_size > 0.0).then(|| 0.1 * self.step_size);
        stepper.start(max_h0).map_err(|error| self.failure(error))?;
        let locator = EventLocator::new(stepper.as_mut()).map_err(|error| self.failure(error))?;
        Ok(Integration { stepper, locator })
    }

    /// The error of the runtime behind a failed step, or the failure of the
    /// integrator.
    fn failure(&self, error: StepperError) -> &'static str {
        let t = self
            .integration
            .as_ref()
            .map_or(f64::NAN, |integration| integration.stepper.t());
        let runtime = self.error.take();
        crate::omclog::warning(
            crate::omclog::STDOUT,
            false,
            &alloc::format!(
                "gbode (stand-alone) failed after t = {t}: {error}{}",
                runtime.map_or(String::new(), |e| alloc::format!(" ({e})"))
            ),
        );
        runtime.unwrap_or(SOLVER_FAILED_ERR)
    }

    /// Integrates from `t`, `y` to `target`, not past `limit`, the next
    /// sample or time event, nor the stop time: [`GbStep::Reached`] with the
    /// states interpolated at `target`, or [`GbStep::Root`] at the first
    /// state event, with the states there; [`Gbode::event_left`] then gives
    /// the left end of its interval. After an event the driver handles it
    /// and calls [`Gbode::restart`]. With `-noEquidistantTimeGrid` also
    /// [`GbStep::Stepped`] after each accepted step before `target`, with
    /// the states at its end; for the multirate stepper a step of its finest
    /// active level.
    ///
    /// # Errors
    ///
    /// The error of the runtime, or [`SOLVER_FAILED_ERR`].
    pub fn step(&mut self, ode: &mut dyn Ode, target: f64, limit: f64, t: &mut f64, y: &mut [f64]) -> Result<GbStep> {
        // SAFETY: only the lifetime is erased; the pointer is cleared below
        // before `ode` goes out of scope, see `Bridge::with`.
        let pointer: *mut (dyn Ode + 'static) =
            unsafe { core::mem::transmute::<*mut (dyn Ode + '_), _>(ode as *mut dyn Ode) };
        self.ode.set(Some(pointer));
        self.error.set(None);
        let sequential = Sequential::new();
        let result = self.advance(ode, target, limit, t, y);
        drop(sequential);
        self.ode.set(None);
        result
    }

    /// [`Gbode::step`] with the Ode set.
    fn advance(&mut self, ode: &mut dyn Ode, target: f64, limit: f64, t: &mut f64, y: &mut [f64]) -> Result<GbStep> {
        if self.integration.is_none() {
            self.integration = Some(self.start(ode, *t, y)?);
            self.restart = false;
        } else if self.restart {
            // the statistics go on; the integration starts anew from the
            // states after the event
            let integration = self.integration.as_mut().expect("an integration");
            let result = integration
                .stepper
                .restart(*t, y)
                .and_then(|()| integration.locator.restarted(integration.stepper.as_mut()));
            if let Err(error) = result {
                return Err(self.failure(error));
            }
            self.restart = false;
        }
        let target = target.min(self.stop_time);
        if let Some(crossing) = self.pending.take() {
            if crossing.t <= target {
                return Ok(self.root(crossing, t, y));
            }
            self.pending = Some(crossing);
            return self.reached(ode, target, t, y);
        }
        loop {
            let integration = self.integration.as_mut().expect("an integration");
            if integration.stepper.t() >= target {
                return self.reached(ode, target, t, y);
            }
            integration.stepper.set_stop_time(Some(limit.min(self.stop_time)));
            let advance = integration.locator.step(integration.stepper.as_mut());
            match advance {
                Ok(Advance::Accepted) if self.no_grid && integration.stepper.t() < target => {
                    return self.stepped(ode, t, y);
                }
                Ok(Advance::Rejected | Advance::Accepted) => {}
                Ok(Advance::Event(crossing)) => {
                    if crossing.t <= target {
                        return Ok(self.root(crossing, t, y));
                    }
                    // the output at target comes first
                    self.pending = Some(crossing);
                    return self.reached(ode, target, t, y);
                }
                Err(error) => return Err(self.failure(error)),
            }
        }
    }

    /// [`GbStep::Reached`] with the states interpolated at `target`. The
    /// zero-crossing functions are evaluated there once more: the runtime keeps
    /// their last values as those of the point the driver checks next, and GBODE
    /// evaluated them last at the end of its step, beyond `target`, maybe
    /// beyond a crossing still to come.
    fn reached(&mut self, ode: &mut dyn Ode, target: f64, t: &mut f64, y: &mut [f64]) -> Result<GbStep> {
        let n = self.n_states;
        let integration = self.integration.as_ref().expect("an integration");
        let at = integration.locator.interpolate(integration.stepper.as_ref(), target);
        y[..n].copy_from_slice(&at);
        *t = target;
        if self.n_zc > 0 {
            let mut zc = vec![0.0; self.n_zc];
            ode.eval_zc(target, &y[..n], &mut zc)?;
        }
        Ok(GbStep::Reached)
    }

    /// [`GbStep::Stepped`] with the time and states of the stepper after an
    /// accepted step, for `-noEquidistantTimeGrid`. The zero-crossing
    /// functions are evaluated there once more, as in [`Gbode::reached`].
    fn stepped(&mut self, ode: &mut dyn Ode, t: &mut f64, y: &mut [f64]) -> Result<GbStep> {
        let n = self.n_states;
        let integration = self.integration.as_ref().expect("an integration");
        let at = integration.stepper.t();
        y[..n].copy_from_slice(integration.stepper.y());
        *t = at;
        if self.n_zc > 0 {
            let mut zc = vec![0.0; self.n_zc];
            ode.eval_zc(at, &y[..n], &mut zc)?;
        }
        Ok(GbStep::Stepped)
    }

    /// Returns the state event `crossing`: its time and states into `t`
    /// and `y`, its left end for [`Gbode::event_left`].
    fn root(&mut self, crossing: Crossing, t: &mut f64, y: &mut [f64]) -> GbStep {
        let n = self.n_states;
        *t = crossing.t;
        y[..n].copy_from_slice(&crossing.y);
        self.event_left = crossing.left;
        self.root_index = crossing.indicators.first().copied().unwrap_or(0);
        GbStep::Root(crossing.t)
    }
}
