//! [`ProfileOps`]: the profile mode.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::engine::ReplayOps;
use crate::server::{no_traces, BufferId, EngineTrace, GenericTraceRun, InputPayload, OutputKind};

/// The profile mode ([`crate::profile`]).
pub trait ProfileOps {
    /// Turn the profile mode on (`Some`) or off (`None`, returning what it recorded):
    /// `Session::profile_mode`.
    fn profile_mode(
        &mut self,
        _options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        Err(TtError::Device(
            "this engine has no profile mode (`TT_PROFILE` is for a single card's KMD engine)"
                .into(),
        ))
    }
    /// What the profile mode has recorded so far.
    fn profile_report(&mut self) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(None)
    }
    /// [`ProfileOps::profile_mode`] on every card the engine computes on, each card's profile in
    /// card order (a tensor-parallel device's two; one card's otherwise).
    fn profile_mode_cards(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Vec<crate::profile::Profile>, TtError> {
        Ok(self.profile_mode(options)?.into_iter().collect())
    }
    /// [`ProfileOps::profile_report`] of every card, in card order.
    fn profile_reports(&mut self) -> Result<Vec<crate::profile::Profile>, TtError> {
        Ok(self.profile_report()?.into_iter().collect())
    }
    /// The bytes of each unit's timestamp buffer, `None` the default
    /// (`Session::set_profile_buffer`).
    #[doc(hidden)]
    fn set_profile_buffer(&mut self, _bytes: Option<u64>) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// [`ReplayOps::run_generic_trace`] with the timestamper on around the replay alone
    /// (`Session::profile_start`): every unit's data mover stamps its entries. The roles
    /// stamp only if the capture was made while profiling, which a capture through
    /// burn-tt never is. Each unit's buffer holds 1,024 events, so this is for small
    /// traces (a model of one layer); a larger one fails its sync. Silicon only.
    #[doc(hidden)]
    fn profile_generic_trace(
        &mut self,
        _trace: EngineTrace,
        _inputs: &[(BufferId, InputPayload)],
        _outputs: &[(BufferId, OutputKind)],
    ) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        Err(no_traces())
    }
}
