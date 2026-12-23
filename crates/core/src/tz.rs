//! Named time zones (`Europe/Stockholm`) from the IANA time zone database.
//!
//! * The database is compiled in by the `jiff-tzdb` crate (TZif data, the same on every
//!   platform); nothing is read from the system.
//! * `jiff` parses each zone's data the first time it is used.

use std::sync::OnceLock;

use jiff::Timestamp;
use jiff::civil::DateTime;
use jiff::tz::{AmbiguousOffset, TimeZone};

/// A named time zone: an index into the database's zone names, sorted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tz(u16);

/// A time in which a zone has the same UTC offset. In seconds since the epoch; `i64::MIN` and
/// `i64::MAX` stand for no start and no end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stretch {
    /// Seconds ahead of UTC.
    pub offset: i32,
    pub from: i64,
    /// The first second after it.
    pub until: i64,
}

/// The database's zone names, sorted, and each zone's data once read.
struct Zones {
    names: Vec<&'static str>,
    data: Vec<OnceLock<TimeZone>>,
}

fn zones() -> &'static Zones {
    static ZONES: OnceLock<Zones> = OnceLock::new();
    ZONES.get_or_init(|| {
        let mut names: Vec<&'static str> = jiff_tzdb::available().collect();
        names.sort_unstable();
        let data = names.iter().map(|_| OnceLock::new()).collect();
        Zones { names, data }
    })
}

/// The seconds since the epoch that `jiff` can represent (years -9999 to 9999). Instants
/// outside take the offset at the nearest end.
fn clamp_second(s: i64) -> i64 {
    s.clamp(Timestamp::MIN.as_second(), Timestamp::MAX.as_second())
}

/// The local date-time `local` seconds after 1970-01-01T00:00, clamped as
/// [`clamp_second`] does.
fn civil(local: i64) -> DateTime {
    // Local times reach a day past the instants' range at either end.
    let lo = Timestamp::MIN.as_second() + 86_400;
    let hi = Timestamp::MAX.as_second() - 86_400;
    TimeZone::UTC.to_datetime(Timestamp::from_second(local.clamp(lo, hi)).expect("in range"))
}

impl Tz {
    /// The zone named `name` (exactly, else ignoring case).
    pub fn find(name: &str) -> Option<Tz> {
        let (canonical, _) = jiff_tzdb::get(name)?;
        let i = zones().names.binary_search(&canonical).ok()?;
        Some(Tz(i as u16))
    }

    /// The zone's name, as the database spells it.
    pub fn name(self) -> &'static str {
        zones().names[self.0 as usize]
    }

    /// The release of the time zone database (`2026f`).
    pub fn database_version() -> &'static str {
        jiff_tzdb::VERSION
    }

    fn zone(self) -> &'static TimeZone {
        let z = zones();
        z.data[self.0 as usize].get_or_init(|| {
            let name = z.names[self.0 as usize];
            let (_, tzif) = jiff_tzdb::get(name).expect("a listed zone");
            TimeZone::tzif(name, tzif).expect("the bundled TZif data is valid")
        })
    }

    /// The UTC offset (seconds east) at the instant `utc` (seconds since the epoch).
    pub fn offset_at(self, utc: i64) -> i32 {
        let t = Timestamp::from_second(clamp_second(utc)).expect("in range");
        self.zone().to_offset(t).seconds()
    }

    /// The stretch of time around the instant `utc` in which the offset stays the same.
    pub fn stretch(self, utc: i64) -> Stretch {
        let at = clamp_second(utc);
        let offset = self.offset_at(at);
        let instant = |s: i64| Timestamp::from_second(clamp_second(s)).expect("in range");
        // Some changes are only of the zone's abbreviation.
        let from = self
            .zone()
            .preceding(instant(at + 1))
            .map(|change| change.timestamp().as_second())
            .find(|&s| self.offset_at(s - 1) != offset);
        let until = self
            .zone()
            .following(instant(at))
            .find(|change| change.offset().seconds() != offset)
            .map(|change| change.timestamp().as_second());
        Stretch {
            offset,
            from: from.unwrap_or(i64::MIN),
            until: until.unwrap_or(i64::MAX),
        }
    }

    /// The offset of the local time `local` (seconds since the epoch, in wall-clock
    /// time), and `local` moved past a gap if it falls in one (as Java does: by the
    /// gap's length). In an overlap, `prefer` wins if it is one of the two offsets,
    /// else the earlier one (the offset before the change).
    pub fn resolve(self, local: i64, prefer: Option<i32>) -> (i64, i32) {
        match self.zone().to_ambiguous_timestamp(civil(local)).offset() {
            AmbiguousOffset::Unambiguous { offset } => (local, offset.seconds()),
            AmbiguousOffset::Gap { before, after } => {
                let (before, after) = (before.seconds(), after.seconds());
                (local + (after - before) as i64, after)
            }
            AmbiguousOffset::Fold { before, after } => match prefer {
                Some(p) if p == after.seconds() => (local, p),
                _ => (local, before.seconds()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temporal::days_from_civil;

    fn utc(y: i64, m: u32, d: u32, h: i64) -> i64 {
        days_from_civil(y, m, d) * 86_400 + h * 3600
    }

    #[test]
    fn offsets() {
        let sto = Tz::find("Europe/Stockholm").unwrap();
        assert_eq!(sto.name(), "Europe/Stockholm");
        assert_eq!(Tz::find("europe/stockholm"), Some(sto));
        assert!(Tz::find("Frost/Nixon").is_none());
        assert_eq!(sto.offset_at(utc(1984, 10, 11, 12)), 3600);
        assert_eq!(sto.offset_at(utc(1984, 7, 20, 12)), 7200);
        assert_eq!(sto.offset_at(utc(1818, 7, 21, 12)), 3208); // local mean time, +00:53:28
        // Past the table, from the rule: last Sunday of March at 01:00 UTC.
        assert_eq!(sto.offset_at(utc(2100, 3, 28, 0)), 3600);
        assert_eq!(sto.offset_at(utc(2100, 3, 28, 1)), 7200);
        assert_eq!(sto.offset_at(utc(2100, 10, 31, 0)), 7200);
        assert_eq!(sto.offset_at(utc(2100, 10, 31, 1)), 3600);
        assert_eq!(
            Tz::find("Australia/Eucla")
                .unwrap()
                .offset_at(utc(2015, 7, 21, 0)),
            8 * 3600 + 45 * 60
        );
        assert_eq!(
            Tz::find("Pacific/Honolulu")
                .unwrap()
                .offset_at(utc(1984, 10, 28, 0)),
            -10 * 3600
        );
        // Southern hemisphere: daylight time spans the new year.
        let syd = Tz::find("Australia/Sydney").unwrap();
        assert_eq!(syd.offset_at(utc(2090, 1, 15, 0)), 11 * 3600);
        assert_eq!(syd.offset_at(utc(2090, 7, 15, 0)), 10 * 3600);
        // Daylight time of two hours, from the rule.
        let troll = Tz::find("Antarctica/Troll").unwrap();
        assert_eq!(troll.offset_at(utc(2030, 7, 1, 0)), 2 * 3600);
        assert_eq!(troll.offset_at(utc(2030, 1, 1, 0)), 0);
        // The last change before the rule takes over (British summer time ended on
        // 22 October in 1995).
        let lon = Tz::find("Europe/London").unwrap();
        assert_eq!(lon.offset_at(utc(1995, 10, 22, 0)), 3600);
        assert_eq!(lon.offset_at(utc(1995, 10, 22, 2)), 0);
        // Instants beyond the years -9999..=9999 take the offset at the nearest end.
        assert_eq!(sto.offset_at(i64::MAX), sto.offset_at(utc(9999, 12, 31, 0)));
        assert_eq!(sto.offset_at(i64::MIN), sto.offset_at(utc(-9999, 1, 1, 0)));
        assert_eq!(Tz::database_version(), "2026f");
    }

    #[test]
    fn stretches_end_where_the_offset_changes() {
        let sto = Tz::find("Europe/Stockholm").unwrap();
        let (spring, autumn) = (utc(2024, 3, 31, 1), utc(2024, 10, 27, 1));
        let summer = Stretch {
            offset: 7200,
            from: spring,
            until: autumn,
        };
        for at in [spring, spring + 1, autumn - 1] {
            assert_eq!(sto.stretch(at), summer);
        }
        assert_eq!(sto.stretch(spring - 1).until, spring);
        assert_eq!(sto.stretch(autumn).from, autumn);
        assert_eq!(sto.stretch(utc(2100, 7, 1, 0)).from, utc(2100, 3, 28, 1));
        assert_eq!(sto.stretch(i64::MIN).from, i64::MIN);
        // Every stretch starts where the one before ends, with another offset.
        for name in [
            "Europe/London",
            "Africa/Monrovia",
            "America/Sao_Paulo",
            "Asia/Kolkata",
        ] {
            let zone = Tz::find(name).unwrap();
            let mut last = zone.stretch(i64::MIN);
            while last.until < utc(2060, 1, 1, 0) {
                let next = zone.stretch(last.until);
                assert_eq!(next.from, last.until, "{name}");
                assert_ne!(next.offset, last.offset, "{name}");
                assert_eq!(zone.stretch(next.from - 1), last, "{name}");
                last = next;
            }
        }
        let fixed = Tz::find("UTC").unwrap().stretch(0);
        assert_eq!(
            fixed,
            Stretch {
                offset: 0,
                from: i64::MIN,
                until: i64::MAX
            }
        );
    }

    #[test]
    fn local_times() {
        let sto = Tz::find("Europe/Stockholm").unwrap();
        let local = |y, m, d, h| utc(y, m, d, h);
        // A gap: 2017-03-26 02:30 does not exist, it becomes 03:30 +02:00.
        assert_eq!(
            sto.resolve(local(2017, 3, 26, 2) + 1800, None),
            (local(2017, 3, 26, 3) + 1800, 7200)
        );
        // An overlap: 2017-10-29 02:30 happens twice; the earlier offset wins unless preferred.
        assert_eq!(sto.resolve(local(2017, 10, 29, 2) + 1800, None).1, 7200);
        assert_eq!(
            sto.resolve(local(2017, 10, 29, 2) + 1800, Some(3600)).1,
            3600
        );
        assert_eq!(sto.resolve(local(2017, 10, 29, 12), Some(7200)).1, 3600);
        assert_eq!(sto.resolve(i64::MAX, None).1, 3600);
        assert_eq!(sto.resolve(i64::MIN, None).1, sto.offset_at(i64::MIN));
    }
}
