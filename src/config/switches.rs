//! The switches a run was started with: every `SWARMLLM_*` variable that is not
//! one of the settings a variable may hold (`Config::apply_env_overrides`).
//!
//! They turn one rule off for a comparison, belong to one run, and are easily
//! left behind: a restart script here carried `SWARMLLM_ROOM_LOST_HOLD=0` into a
//! node that then fetched 46 parts and gave 38 back in a day, and its log was
//! searched for a fault in the rule four times, since nothing said the rule was
//! off (2026-12-29). An update's restart hands the environment on, so such a
//! switch outlives the version it was meant for.
//!
//! So the start of a run names them, and so does the diagnostics report. A value
//! is told only where it is a number: a path or a word may be private.
//!
//! Prior art: the Linux kernel prints its command line at boot; PostgreSQL's
//! `pg_settings.source` says where a value that is not the default came from.

use std::ffi::OsString;

const PREFIX: &str = "SWARMLLM_";

/// The variables that hold a setting, which the resolved configuration tells.
const SETTINGS: [&str; 7] = [
    "SWARMLLM_API_KEY",
    "SWARMLLM_INFERENCE_GPU_LAYERS",
    "SWARMLLM_INFERENCE_MODEL_PATH",
    "SWARMLLM_LOGGING_LEVEL",
    "SWARMLLM_NETWORK_BOOTSTRAP_PEERS",
    "SWARMLLM_NODE_DATA_DIR",
    "SWARMLLM_NODE_LISTEN_PORT",
];

/// The switches this process carries, by name; empty for a run started as a
/// user starts one.
pub(crate) fn of_this_run() -> Vec<String> {
    named(std::env::vars_os())
}

fn named(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<String> {
    let mut switches: Vec<String> = vars
        .filter_map(|(name, value)| {
            let name = name.into_string().ok()?;
            let known = SETTINGS.contains(&name.as_str())
                || crate::update_restart::SET_BY_A_RESTART.contains(&name.as_str());
            if !name.starts_with(PREFIX) || known {
                return None;
            }
            let number = value.to_str().filter(|v| v.parse::<f64>().is_ok());
            Some(match number {
                Some(number) => format!("{name}={number}"),
                None => name,
            })
        })
        .collect();
    switches.sort();
    switches
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(vars: &[(&str, &str)]) -> Vec<String> {
        named(vars.iter().map(|(n, v)| (n.into(), v.into())))
    }

    #[test]
    fn a_run_names_its_switches_and_tells_only_numbers() {
        assert_eq!(
            of(&[
                ("SWARMLLM_ROOM_LOST_HOLD", "0"),
                ("SWARMLLM_FLOW_PATH", "/home/someone/flow"),
                ("SWARMLLM_API_KEY", "12345"),
                ("SWARMLLM_NODE_DATA_DIR", "/home/someone"),
                ("OPENAI_API_KEY", "1"),
                ("PATH", "/usr/bin"),
            ]),
            ["SWARMLLM_FLOW_PATH", "SWARMLLM_ROOM_LOST_HOLD=0"]
        );
        assert!(of(&[("SWARMLLM_LOGGING_LEVEL", "debug")]).is_empty());
        // What an update's restart sets, on Windows above all, is no switch.
        let of_a_restart = crate::update_restart::SET_BY_A_RESTART.map(|name| (name, "1234"));
        assert!(of(&of_a_restart).is_empty());
    }

    /// A setting the configuration learns to read from a variable is one here
    /// too: its value may be a key, and it is no switch.
    #[test]
    fn every_setting_read_from_a_variable_is_known_here() {
        let config = include_str!("mod.rs");
        let read = config
            .split("std::env::var(\"")
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .filter(|name| name.starts_with(PREFIX));
        let mut seen = 0;
        for name in read {
            assert!(SETTINGS.contains(&name), "{name} holds a setting");
            seen += 1;
        }
        assert!(seen > 0, "the settings' variables are read in mod.rs");
    }
}
