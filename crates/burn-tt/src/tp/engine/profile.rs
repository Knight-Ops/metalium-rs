//! [`ProfileOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::ProfileOps;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> ProfileOps for TpEngine<T>
where
    Session<T>: Send,
{
    /// Card 0's profile: [`ProfileOps::profile_mode_cards`] returns both.
    fn profile_mode(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(self.profile_mode_cards(options)?.into_iter().next())
    }
    fn profile_report(&mut self) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(self.profile_reports()?.into_iter().next())
    }
    /// Both cards' sessions into (or out of) the profile mode, both idle first. Each card's
    /// eager ops are then synced and timed alone, and its replays stamp their next window of
    /// ops; a mesh's exchanges and replays issue both cards before either syncs
    /// (`Session::defer_sync`), so neither waits out a deadline for the other's half.
    fn profile_mode_cards(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Vec<crate::profile::Profile>, TtError> {
        if options.is_some() {
            crate::report::start_reporting();
        }
        self.mesh.sync()?;
        let mut reports = Vec::new();
        for c in 0..2 {
            match self.mesh.card(c).profile_mode(options) {
                Ok(r) => reports.push(r),
                Err(e) => {
                    // Neither card left in it alone.
                    if options.is_some() && c == 1 {
                        let _ = self.mesh.card(0).profile_mode(None);
                    }
                    return Err(TtError::from(e));
                }
            }
        }
        let mut out = Vec::new();
        for (c, r) in reports.into_iter().enumerate() {
            if let Some(device) = r {
                out.push(self.card_profile(c, device));
            }
        }
        self.replay_times = options.is_some().then(Default::default);
        Ok(out)
    }
    fn profile_reports(&mut self) -> Result<Vec<crate::profile::Profile>, TtError> {
        let mut out = Vec::new();
        for c in 0..2 {
            if let Some(device) = self.mesh.card(c).profile_report().map_err(TtError::from)? {
                out.push(self.card_profile(c, device));
            }
        }
        Ok(out)
    }
}
