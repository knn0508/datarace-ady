# External data log
| Item | Source | Published | Licence | Use |
|------|--------|-----------|---------|-----|
| Azerbaijan public holidays, substituted days off, Eid (Islamic-calendar computed) | python-holidays 0.109 (`holidays.AZ`), https://github.com/vacanza/holidays | package release must be verified <= 2026-03-01 (TODO Agent 00: check PyPI release date of pinned version) | MIT | data/processed/calendar.parquet |
| Ramadan flag | convertdate 2.5.1 (Islamic calendar arithmetic) | n/a, pure arithmetic | MIT | is_ramadan |
| School breaks | NOT sourced from an official list: approximate fixed windows (summer 16 Jun-14 Sep, New Year 30 Dec-7 Jan, Novruz 20-27 Mar) | n/a | n/a | is_school_break; low confidence |

Risks: 2026 substituted days off and "(observed)" rules come from the library, not verified against the official cabinet decree; 2026 Eid dates are astronomical predictions (+-1 day). If the pinned library version post-dates 2026-03-01 and its 2026 data was edited after that date, this is a compliance risk: pin an older release if so.
