"""Exchange calendar; supports regular and extended market sessions."""
from datetime import datetime, timezone, time, date, timedelta
from functools import lru_cache
import logging
import zoneinfo

LOG = logging.getLogger('trading_control.calendar')


def get_easter_sunday(year: int) -> date:
    """Computes Western Easter Sunday using the Anonymous Gregorian Computus algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


@lru_cache(maxsize=16)
def get_nyse_holidays(year: int) -> frozenset:
    """
    Returns the set of official US NYSE exchange observed holidays for a given year.
    Covers all 10 NYSE observed holidays:
    1. New Year's Day (Jan 1; if Sun, observed Mon Jan 2; Sat not observed on Fri per NYSE Rule 7.2)
    2. Martin Luther King Jr. Day (3rd Monday in January)
    3. Washington's Birthday / Presidents Day (3rd Monday in February)
    4. Good Friday (Friday before Easter Sunday)
    5. Memorial Day (Last Monday in May)
    6. Juneteenth National Independence Day (June 19 observed: Fri if Sat, Mon if Sun)
    7. Independence Day (July 4 observed: Fri if Sat, Mon if Sun)
    8. Labor Day (1st Monday in September)
    9. Thanksgiving Day (4th Thursday in November)
    10. Christmas Day (December 25 observed: Fri if Sat, Mon if Sun)
    """
    holidays = set()

    # 1. New Year's Day (Jan 1)
    nyd = date(year, 1, 1)
    if nyd.weekday() == 6:  # Sunday -> observed Monday Jan 2
        holidays.add(date(year, 1, 2))
    elif nyd.weekday() != 5:  # Monday - Friday
        holidays.add(nyd)

    # 2. Martin Luther King Jr. Day (3rd Monday in January)
    jan1_w = date(year, 1, 1).weekday()
    first_mon_jan = 1 + (0 - jan1_w) % 7
    holidays.add(date(year, 1, first_mon_jan + 14))

    # 3. Washington's Birthday / Presidents Day (3rd Monday in February)
    feb1_w = date(year, 2, 1).weekday()
    first_mon_feb = 1 + (0 - feb1_w) % 7
    holidays.add(date(year, 2, first_mon_feb + 14))

    # 4. Good Friday (Friday before Easter)
    easter = get_easter_sunday(year)
    holidays.add(easter - timedelta(days=2))

    # 5. Memorial Day (Last Monday in May)
    may31_w = date(year, 5, 31).weekday()
    holidays.add(date(year, 5, 31 - may31_w))

    # 6. Juneteenth National Independence Day (June 19 observed)
    june19 = date(year, 6, 19)
    if june19.weekday() == 5:
        holidays.add(date(year, 6, 18))
    elif june19.weekday() == 6:
        holidays.add(date(year, 6, 20))
    else:
        holidays.add(june19)

    # 7. Independence Day (July 4 observed)
    july4 = date(year, 7, 4)
    if july4.weekday() == 5:
        holidays.add(date(year, 7, 3))
    elif july4.weekday() == 6:
        holidays.add(date(year, 7, 5))
    else:
        holidays.add(july4)

    # 8. Labor Day (1st Monday in September)
    sep1_w = date(year, 9, 1).weekday()
    first_mon_sep = 1 + (0 - sep1_w) % 7
    holidays.add(date(year, 9, first_mon_sep))

    # 9. Thanksgiving Day (4th Thursday in November)
    nov1_w = date(year, 11, 1).weekday()
    first_thu_nov = 1 + (3 - nov1_w) % 7
    holidays.add(date(year, 11, first_thu_nov + 21))

    # 10. Christmas Day (December 25 observed)
    dec25 = date(year, 12, 25)
    if dec25.weekday() == 5:
        holidays.add(date(year, 12, 24))
    elif dec25.weekday() == 6:
        holidays.add(date(year, 12, 26))
    else:
        holidays.add(dec25)

    return frozenset(holidays)


def _as_ny_date(d: date) -> date:
    """Normalizes a date or datetime (converting aware datetimes to America/New_York) into a plain date."""
    if isinstance(d, datetime):
        if d.tzinfo is not None:
            return d.astimezone(zoneinfo.ZoneInfo("America/New_York")).date()
        return d.date()
    return d


def is_nyse_holiday(d: date) -> bool:
    """Returns True if the given date is an official NYSE exchange holiday."""
    d_norm = _as_ny_date(d)
    return d_norm in get_nyse_holidays(d_norm.year)


@lru_cache(maxsize=16)
def get_nyse_early_closes(year: int) -> dict:
    """Returns NYSE Rule 7.2 regular-session 13:00 ET early-close dates for a given year."""
    holidays = get_nyse_holidays(year)
    early = {}

    # 1. July 3 when weekday (Mon-Fri) and not already the observed July 4 holiday
    july3 = date(year, 7, 3)
    if july3.weekday() < 5 and july3 not in holidays and date(year, 7, 4).weekday() in (1, 2, 3, 4):
        early[july3] = time(13, 0)

    # 2. Day after Thanksgiving (4th Friday in November)
    nov1_w = date(year, 11, 1).weekday()
    first_thu_nov = 1 + (3 - nov1_w) % 7
    black_friday = date(year, 11, first_thu_nov + 21) + timedelta(days=1)
    if black_friday not in holidays:
        early[black_friday] = time(13, 0)

    # 3. Christmas Eve (Dec 24 when Mon-Thu and not observed Christmas holiday)
    dec24 = date(year, 12, 24)
    if dec24.weekday() < 4 and dec24 not in holidays:
        early[dec24] = time(13, 0)

    return early


def get_nyse_early_close_time(d: date):
    """Returns time(13, 0) if d is an NYSE early-close session, else None."""
    d_norm = _as_ny_date(d)
    return get_nyse_early_closes(d_norm.year).get(d_norm)


BROAD_BASED_ETF_OPTION_SYMBOLS = frozenset({
    "SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "TLT", "SLV", "GLD",
    "EEM", "EWZ", "FXI", "SMH", "XBI", "KRE", "ARKK", "GDX", "IBIT",
    "IEF", "SHY", "BND", "AGG", "TMF", "UNG",
})


def _coerce_ny_date(val) -> date:
    """Coerces date, datetime, or ISO date string ('YYYY-MM-DD...') to a plain NY date."""
    if isinstance(val, str):
        raw = val.strip()
        if "T" in raw or " " in raw:
            from .types import parse_timestamp
            try:
                return parse_timestamp(raw).astimezone(zoneinfo.ZoneInfo("America/New_York")).date()
            except Exception:
                pass
        return date.fromisoformat(raw[:10])
    return _as_ny_date(val)


def session_close_et(
    session_date,
    asset: str = "equity",
    symbol: str | None = None,
    eligible_extended_close: bool | None = None,
) -> time:
    """Returns regular-session close time in America/New_York local time.

    - Cash equities & standard single-stock options: 16:00 ET (13:00 ET on NYSE shortened sessions
      such as the day after Thanksgiving / Nov 27, Christmas Eve / Dec 24, and July 3).
    - Eligible broad-based ETF / index options (e.g., SPY, QQQ, IWM, TLT, XLF, or
      `asset='option_etf'` / `eligible_extended_close=True`): 16:15 ET normal / 13:15 ET early close.
    """
    d_norm = _coerce_ny_date(session_date)
    ec_t = get_nyse_early_close_time(d_norm)
    is_early = ec_t is not None
    asset_l = str(asset or "equity").strip().lower()
    sym_u = str(symbol or "").strip().upper()
    if eligible_extended_close is None:
        use_ext_opt = (
            asset_l in ("option_etf", "etf_option", "index_option", "broad_etf_option")
            or (asset_l == "option" and sym_u in BROAD_BASED_ETF_OPTION_SYMBOLS)
        )
    else:
        use_ext_opt = bool(eligible_extended_close) and asset_l in (
            "option", "option_etf", "etf_option", "index_option", "broad_etf_option"
        )
    if is_early:
        return time(13, 15) if use_ext_opt else time(13, 0)
    return time(16, 15) if use_ext_opt else time(16, 0)


def option_expiration_close_utc(
    expiry_date,
    symbol: str | None = None,
    eligible_extended_close: bool | None = None,
) -> datetime:
    """Returns timezone-aware UTC datetime for an option expiration session's official market close.

    Accounts for America/New_York DST offsets and NYSE shortened sessions (13:00 ET standard
    equity options, 13:15 ET eligible broad-based ETF/index options; 16:00 / 16:15 ET normal).
    """
    d_norm = _coerce_ny_date(expiry_date)
    ny = zoneinfo.ZoneInfo("America/New_York")
    close_t = session_close_et(
        d_norm,
        asset="option",
        symbol=symbol,
        eligible_extended_close=eligible_extended_close,
    )
    return datetime.combine(d_norm, close_t, tzinfo=ny).astimezone(timezone.utc)


@lru_cache(maxsize=16)
def get_dtcc_bank_holidays(year: int) -> frozenset:
    """Returns Federal Reserve / DTCC non-settlement holidays (NYSE holidays + Columbus Day + Veterans Day)."""
    bank_holidays = set(get_nyse_holidays(year))

    # Columbus Day / Indigenous Peoples' Day (2nd Monday in October)
    oct1_w = date(year, 10, 1).weekday()
    first_mon_oct = 1 + (0 - oct1_w) % 7
    bank_holidays.add(date(year, 10, first_mon_oct + 7))

    # Veterans Day (Nov 11; Federal Reserve / DTCC observes Monday Nov 12 when Nov 11 falls on Sunday)
    vet = date(year, 11, 11)
    if vet.weekday() == 6:
        bank_holidays.add(date(year, 11, 12))
    elif vet.weekday() < 5:
        bank_holidays.add(vet)

    return frozenset(bank_holidays)


def is_dtcc_settlement_holiday(d: date) -> bool:
    """Returns True when US equity/options exchanges are open on d but Federal Reserve/DTCC T+1 settlement is closed."""
    d_norm = _as_ny_date(d)
    return d_norm.weekday() < 5 and (d_norm in get_dtcc_bank_holidays(d_norm.year)) and not is_nyse_holiday(d_norm)


def next_dtcc_settlement_date(trade_date: date) -> date:
    """Returns the T+1 DTCC settlement date for trades executed on trade_date (advances to T+2 across bank holidays)."""
    cand = _as_ny_date(trade_date) + timedelta(days=1)
    while cand.weekday() >= 5 or cand in get_dtcc_bank_holidays(cand.year):
        cand += timedelta(days=1)
    return cand


def get_next_nyse_session_date(start_date: date) -> date:
    """Finds the next regular trading session date following start_date, skipping weekends and holidays."""
    cand = _as_ny_date(start_date) + timedelta(days=1)
    while cand.weekday() >= 5 or is_nyse_holiday(cand):
        cand += timedelta(days=1)
    return cand


def has_upcoming_nyse_holiday(ref_date: date, lookahead_days: int = 4) -> bool:
    """Returns True if an official NYSE exchange holiday falls within (ref_date, ref_date + lookahead_days].
    Automatically evaluates True before holiday closures (e.g., Mon-Wed of Thanksgiving week,
    pre-Christmas, pre-New Year's, Thu-Fri before Monday holidays) and reverts to False once passed."""
    if lookahead_days <= 0:
        return False
    ref_d = _as_ny_date(ref_date)
    for offset in range(1, lookahead_days + 1):
        if is_nyse_holiday(ref_d + timedelta(days=offset)):
            return True
    return False


def get_effective_min_dte(base_min_dte: int = 7, config: dict | None = None, ref_date: date | None = None) -> int:
    """Returns effective minimum DTE, automatically raising to holiday_week_min_dte during NYSE holiday
    lookahead windows when configured and auto-reverting to base_min_dte once the holiday passes."""
    base = int(base_min_dte)
    if not isinstance(config, dict):
        return base
    holiday_min_raw = config.get("holiday_week_min_dte")
    if holiday_min_raw in (None, "", False, 0):
        return base
    holiday_min = int(holiday_min_raw)
    if holiday_min <= base:
        return base
    lookahead = int(config.get("holiday_week_lookahead_days", 4))
    if ref_date is None:
        ref_d = datetime.now(zoneinfo.ZoneInfo("America/New_York")).date()
    else:
        ref_d = _as_ny_date(ref_date)
    if has_upcoming_nyse_holiday(ref_d, lookahead_days=lookahead):
        return holiday_min
    return base


def is_pre_weekend_or_holiday_session(sess_date: date) -> bool:
    """Returns True when sess_date is an active NYSE trading day whose next regular NYSE session
    is >= 2 calendar days away (Fridays before weekends, Wednesdays before Thanksgiving,
    or any trading session immediately preceding an NYSE holiday)."""
    d_norm = _as_ny_date(sess_date)
    if d_norm.weekday() >= 5 or is_nyse_holiday(d_norm):
        return False
    return (get_next_nyse_session_date(d_norm) - d_norm).days >= 2


def get_pre_closure_entry_cutoff_status(
    now_dt: datetime | None = None,
    session: dict | None = None,
    config: dict | None = None,
) -> dict:
    """Computes pre-weekend / pre-holiday / early-close entry cutoff and final-30m audit windows.

    - Blocks brand-new long option entries within `pre_weekend_option_cutoff_minutes` (default 150m)
      before any weekend or NYSE holiday close (`13:30 ET` normal Fridays, `10:30 ET` on `13:00 ET`
      early-close sessions like Black Friday or Christmas Eve).
    - Activates `half_day_strict_mode` throughout `13:00 ET` early-close sessions (requiring high
      confluence and 50% reduced new option budget).
    - Activates `in_pre_weekend_audit_window` inside the final `pre_weekend_audit_window_minutes`
      (default 30m) before weekend/holiday closes so dying counter-regime options and flat/red
      intraday sniper equities are cleanly flattened rather than carried across a multi-day gap.
    """
    cfg = config if isinstance(config, dict) else {}
    sess = session if isinstance(session, dict) else {}
    ny = zoneinfo.ZoneInfo("America/New_York")
    if now_dt is not None:
        now_utc = now_dt.astimezone(timezone.utc) if now_dt.tzinfo is not None else now_dt.replace(tzinfo=timezone.utc)
    elif sess.get("now"):
        try:
            from .types import parse_timestamp
            now_utc = parse_timestamp(str(sess["now"])).astimezone(timezone.utc)
        except Exception:
            now_utc = datetime.now(timezone.utc)
    else:
        now_utc = datetime.now(timezone.utc)
    now_ny = now_utc.astimezone(ny)
    sess_raw = str(sess.get("session") or "").strip()[:10]
    try:
        sess_date = date.fromisoformat(sess_raw) if sess_raw else now_ny.date()
    except ValueError:
        sess_date = now_ny.date()

    is_trading_day = (sess_date.weekday() < 5) and (not is_nyse_holiday(sess_date))
    ec_t = get_nyse_early_close_time(sess_date) if is_trading_day else None
    is_early_close = is_trading_day and (bool(sess.get("is_early_close")) or (ec_t is not None))
    is_pre_closure = is_pre_weekend_or_holiday_session(sess_date)
    close_t = ec_t if ec_t is not None else (time(13, 0) if is_early_close else time(16, 0))
    cal_close_utc = datetime.combine(sess_date, close_t, tzinfo=ny).astimezone(timezone.utc)
    sess_mh = str(sess.get("market_hours") or "").strip().lower()
    is_regular_sess = (not bool(sess.get("is_extended"))) and sess_mh in ("", "regular_hours")
    if sess.get("close") and is_regular_sess:
        try:
            from .types import parse_timestamp
            parsed_cls = parse_timestamp(str(sess["close"])).astimezone(timezone.utc)
            if parsed_cls.astimezone(ny).date() == sess_date:
                reg_close_utc = min(parsed_cls, cal_close_utc) if is_early_close else parsed_cls
            else:
                reg_close_utc = cal_close_utc
        except Exception:
            reg_close_utc = cal_close_utc
    else:
        reg_close_utc = cal_close_utc

    mins_to_close = (reg_close_utc - now_utc).total_seconds() / 60.0
    opt_cutoff_mins = float(cfg.get("pre_weekend_option_cutoff_minutes", 150.0))
    audit_win_mins = float(cfg.get("pre_weekend_audit_window_minutes", 30.0))
    cutoff_enabled = bool(cfg.get("pre_weekend_entry_cutoff_enabled", True))

    block_new_options = bool(
        cutoff_enabled
        and is_pre_closure
        and opt_cutoff_mins > 0.0
        and 0.0 <= mins_to_close <= opt_cutoff_mins
    )
    in_pre_weekend_audit_window = bool(
        cutoff_enabled
        and is_pre_closure
        and audit_win_mins > 0.0
        and 0.0 <= mins_to_close <= audit_win_mins
    )
    half_day_strict_mode = bool(cutoff_enabled and is_early_close)
    return {
        "session_date": sess_date.isoformat(),
        "is_early_close": is_early_close,
        "is_pre_weekend_or_holiday": is_pre_closure,
        "mins_to_close": round(mins_to_close, 2),
        "option_cutoff_minutes": opt_cutoff_mins,
        "block_new_options": block_new_options,
        "half_day_strict_mode": half_day_strict_mode,
        "half_day_budget_mult": float(cfg.get("half_day_option_budget_mult", 0.50)) if half_day_strict_mode else 1.0,
        "in_pre_weekend_audit_window": in_pre_weekend_audit_window,
    }


def market_session(now=None, include_extended=False):
    try:
        import exchange_calendars as xcals
        import pandas as pd
        has_xcals = True
    except ImportError:
        has_xcals = False

    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('Timezone-aware clock required')
    ny = zoneinfo.ZoneInfo('America/New_York')
    now_ny = now.astimezone(ny)
    d_ny = now_ny.date()

    weekday = now_ny.weekday()  # 0 = Monday, 4 = Friday, 5 = Saturday, 6 = Sunday
    t = now_ny.time()
    early_close_t = get_nyse_early_close_time(d_ny)
    is_settle_hol = is_dtcc_settlement_holiday(d_ny)
    next_settle = str(next_dtcc_settlement_date(d_ny))

    # Weekend recess: Friday 20:00 ET through Sunday 20:00 ET (market strictly closed)
    if weekday == 5 or (weekday == 6 and t < time(20, 0)) or (weekday == 4 and t >= time(20, 0)):
        return {
            'open': False,
            'session': None,
            'close': None,
            'market_hours': 'weekend_recess',
            'is_extended': False,
            'is_early_close': False,
            'is_settlement_holiday': False,
            'next_settlement_date': next_settle,
        }

    if has_xcals:
        try:
            instant = pd.Timestamp(now).floor('min')
            cal = xcals.get_calendar('XNYS')
            
            # 1. Regular market hours (09:30 - 16:00 ET, or 09:30 - 13:00 ET on early-close sessions)
            if cal.is_open_on_minute(instant):
                session = cal.minute_to_session(instant)
                sess_close = cal.session_close(session)
                is_ec = sess_close.tz_convert(ny).time() < time(16, 0)
                return {
                    'open': True,
                    'session': str(session.date()),
                    'open_time': cal.session_open(session).isoformat(),
                    'close': sess_close.isoformat(),
                    'market_hours': 'regular_hours',
                    'is_extended': False,
                    'is_early_close': is_ec,
                    'is_settlement_holiday': is_settle_hol,
                    'next_settlement_date': next_settle,
                }
                
            # 2. Extended market hours (Pre-market 07:00-09:30 ET, Post-market reg_close-20:00 ET)
            if not include_extended:
                return {
                    'open': False,
                    'session': None,
                    'close': None,
                    'market_hours': None,
                    'is_extended': False,
                    'is_early_close': bool(early_close_t),
                    'is_settlement_holiday': is_settle_hol,
                    'next_settlement_date': next_settle,
                }
                
            session_date = str(d_ny)
            try:
                is_session_day = cal.is_session(pd.Timestamp(session_date))
            except Exception as exc_is_sess:
                LOG.debug('exchange_calendars is_session check failed for %s: %s', session_date, exc_is_sess)
                is_session_day = False
            t = now_ny.time()
            if is_session_day:
                reg_close_et = cal.session_close(pd.Timestamp(session_date)).tz_convert(ny).time()
                in_premarket = time(7, 0) <= t < time(9, 30)
                in_postmarket = reg_close_et <= t < time(20, 0)
                if in_premarket or in_postmarket:
                    ext_close_ny = datetime.combine(d_ny, time(20, 0) if in_postmarket else time(9, 30), tzinfo=ny)
                    return {
                        'open': True,
                        'session': session_date,
                        'close': ext_close_ny.astimezone(timezone.utc).isoformat(),
                        'market_hours': 'extended_hours',
                        'is_extended': True,
                        'is_early_close': reg_close_et < time(16, 0),
                        'is_settlement_holiday': is_settle_hol,
                        'next_settlement_date': next_settle,
                    }
                    
            # 3. 24-Hour Market (all_day_hours): overnight and weekend trading
            if is_session_day and t >= time(20, 0):
                next_sess = cal.next_session(pd.Timestamp(session_date))
            elif is_session_day and t < time(7, 0):
                next_sess = pd.Timestamp(session_date)
            else:
                # Weekend or exchange holiday
                next_sess = cal.date_to_session(pd.Timestamp(session_date), direction='next')
                
            next_open = cal.session_open(next_sess).isoformat()
            next_sess_d = next_sess.date()
            return {
                'open': True,
                'session': str(next_sess_d),
                'close': next_open,
                'market_hours': 'all_day_hours',
                'is_extended': True,
                'is_early_close': bool(get_nyse_early_close_time(next_sess_d)),
                'is_settlement_holiday': is_dtcc_settlement_holiday(next_sess_d),
                'next_settlement_date': str(next_dtcc_settlement_date(next_sess_d)),
            }
        except Exception as exc_xcals:
            LOG.warning('exchange_calendars XNYS lookup failed; falling back to built-in NYSE calendar: %s', exc_xcals)
            has_xcals = False

    if not has_xcals:
        # Standard NYSE hours fallback when exchange_calendars is not installed
        weekday = now_ny.weekday()  # 0 = Monday, 4 = Friday, 5 = Saturday, 6 = Sunday
        is_weekday = weekday < 5
        is_holiday = is_nyse_holiday(d_ny)
        is_session_day = is_weekday and not is_holiday
        t = now_ny.time()
        session_date = str(d_ny)
        reg_close_t = early_close_t or time(16, 0)
        
        # 1. Regular market hours (09:30 - 16:00 ET, or 09:30 - 13:00 ET on early-close sessions)
        if is_session_day and time(9, 30) <= t < reg_close_t:
            reg_open_ny = datetime.combine(d_ny, time(9, 30), tzinfo=ny)
            reg_close_ny = datetime.combine(d_ny, reg_close_t, tzinfo=ny)
            return {
                'open': True,
                'session': session_date,
                'open_time': reg_open_ny.astimezone(timezone.utc).isoformat(),
                'close': reg_close_ny.astimezone(timezone.utc).isoformat(),
                'market_hours': 'regular_hours',
                'is_extended': False,
                'is_early_close': bool(early_close_t),
                'is_settlement_holiday': is_settle_hol,
                'next_settlement_date': next_settle,
            }
            
        # 2. Extended market hours (Pre-market 07:00-09:30 ET, Post-market reg_close-20:00 ET on non-holiday weekdays)
        if not include_extended:
            return {
                'open': False,
                'session': None,
                'close': None,
                'market_hours': None,
                'is_extended': False,
                'is_early_close': bool(early_close_t),
                'is_settlement_holiday': is_settle_hol,
                'next_settlement_date': next_settle,
            }
            
        if is_session_day:
            in_premarket = time(7, 0) <= t < time(9, 30)
            in_postmarket = reg_close_t <= t < time(20, 0)
            if in_premarket or in_postmarket:
                ext_close_ny = datetime.combine(d_ny, time(20, 0) if in_postmarket else time(9, 30), tzinfo=ny)
                return {
                    'open': True,
                    'session': session_date,
                    'close': ext_close_ny.astimezone(timezone.utc).isoformat(),
                    'market_hours': 'extended_hours',
                    'is_extended': True,
                    'is_early_close': bool(early_close_t),
                    'is_settlement_holiday': is_settle_hol,
                    'next_settlement_date': next_settle,
                }
                
        # 3. 24-Hour Market (all_day_hours): overnight and holiday ATS trading
        if is_session_day and t < time(7, 0):
            next_session_date = d_ny
        else:
            next_session_date = get_next_nyse_session_date(d_ny)
            
        next_open_ny = datetime.combine(next_session_date, time(9, 30), tzinfo=ny)
        return {
            'open': True,
            'session': str(next_session_date),
            'close': next_open_ny.astimezone(timezone.utc).isoformat(),
            'market_hours': 'all_day_hours',
            'is_extended': True,
            'is_early_close': bool(get_nyse_early_close_time(next_session_date)),
            'is_settlement_holiday': is_dtcc_settlement_holiday(next_session_date),
            'next_settlement_date': str(next_dtcc_settlement_date(next_session_date)),
        }
