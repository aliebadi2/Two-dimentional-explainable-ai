"""Vocabulary for the plain-language explanation translator.

Channel entries: plain name, family, meaning sentence.
Band entries: the 17 bands of the 32-day STFT front-end (band k = frequency bin
k; period = 32/k days; band 0 is the level, band 16 alternates every 2 days).
"""
from __future__ import annotations

CHANNELS = {
    # sentiment
    "s_sent": ("same-day news sentiment", "sentiment",
               "the average tone of financial-news headlines compiled that morning"),
    "s_ma5": ("5-day sentiment average", "sentiment",
              "the smoothed news tone over the past trading week"),
    "s_ma20": ("20-day sentiment average", "sentiment",
               "the smoothed news tone over the past month"),
    "s_std20": ("sentiment volatility", "sentiment",
                "how unstable the news tone has been over the past month"),
    # price / technical
    "p_mom5": ("5-day price momentum", "momentum",
               "the index return over the past week"),
    "p_mom20": ("20-day price momentum", "momentum",
                "the index return over the past month"),
    "p_mom60": ("60-day price momentum", "momentum",
                "the index return over the past quarter"),
    "p_rsi14": ("14-day RSI", "momentum",
                "a 0-100 gauge of whether the index is overbought or oversold"),
    "p_macd_hist": ("MACD histogram", "momentum",
                    "the gap between short and medium price momentum"),
    "p_vol10": ("10-day volatility", "volatility",
                "how large daily index swings have been over two weeks"),
    "p_vol20": ("20-day volatility", "volatility",
                "how large daily index swings have been over a month"),
    "p_z20": ("20-day z-score", "volatility",
              "how far the index sits from its one-month average"),
    "p_dd252": ("one-year drawdown", "volatility",
                "how far the index is below its 52-week peak"),
    "p_ret1": ("yesterday's return", "momentum",
               "the index return on the previous trading day"),
    "p_ret2": ("return two days ago", "momentum",
               "the index return two trading days back"),
    "p_ret3": ("return three days ago", "momentum",
               "the index return three trading days back"),
    "p_ret4": ("return four days ago", "momentum",
               "the index return four trading days back"),
    "p_ret5": ("return five days ago", "momentum",
               "the index return five trading days back"),
    "p_ret10": ("10-day lagged return", "momentum",
                "the index return from ten trading days back"),
    "p_ret20": ("20-day lagged return", "momentum",
                "the index return from a month ago"),
    "p_mom10": ("10-day price momentum", "momentum",
                "the index return over the past two weeks"),
    "p_vol5": ("5-day volatility", "volatility",
               "how large daily swings have been this week"),
    "p_vol60": ("60-day volatility", "volatility",
                "how large daily swings have been this quarter"),
    "p_vol_ratio": ("volatility ratio", "volatility",
                    "short-term versus long-term volatility"),
    "p_bb_width": ("Bollinger band width", "volatility",
                   "the width of the recent trading range"),
    "p_up_frac20": ("20-day up-day fraction", "momentum",
                    "the share of up days over the past month"),
    "p_skew20": ("20-day return skew", "volatility",
                 "whether recent moves are skewed to large gains or losses"),
    "p_kurt20": ("20-day return kurtosis", "volatility",
                 "how fat-tailed recent daily moves are"),
    "p_max_ret20": ("best day in a month", "volatility",
                    "the largest single-day gain in the past month"),
    "p_min_ret20": ("worst day in a month", "volatility",
                    "the largest single-day loss in the past month"),
    "p_autocorr60": ("60-day autocorrelation", "momentum",
                     "whether daily returns have been trending or mean-reverting"),
    "p_trend_r2_20": ("20-day trend strength", "momentum",
                      "how cleanly the index has trended over the past month"),
    "p_rsi2": ("2-day RSI", "momentum",
               "a very short overbought/oversold gauge"),
    # breadth / cross-section
    "cs_n": ("number of traded stocks", "market breadth",
             "how many stocks actually traded"),
    "cs_ret_mean": ("average stock return", "market breadth",
                    "the mean return across stocks"),
    "cs_ret_median": ("median stock return", "market breadth",
                      "the typical stock's return"),
    "cs_pos_frac": ("fraction of stocks up", "market breadth",
                    "the share of stocks that closed higher"),
    "cs_disp": ("return dispersion", "market breadth",
                "how spread out stock returns were"),
    "cs_lim_up": ("limit-up fraction", "market breadth",
                  "the share of stocks hitting the daily upper price limit"),
    "cs_lim_dn": ("limit-down fraction", "market breadth",
                  "the share of stocks hitting the daily lower price limit"),
    "cs_tov_z20": ("turnover z-score", "market breadth",
                   "trading activity versus its recent norm"),
    "cs_tov_chg5": ("turnover change", "market breadth",
                    "how much trading activity moved this week"),
    "cs_amihud_log": ("illiquidity", "market breadth",
                      "how much price moves per unit of traded value"),
    "cs_spread": ("10-90 return spread", "market breadth",
                  "the gap between the best and worst deciles of stocks"),
    "cs_ew_minus_med": ("equal-weight minus median", "market breadth",
                        "whether small caps are leading or lagging the typical stock"),
    "cs_pos_ma5": ("5-day breadth average", "market breadth",
                   "the smoothed share of up stocks over the week"),
    "cs_pos_ma20": ("20-day breadth average", "market breadth",
                    "the smoothed share of up stocks over the month"),
    "cs_disp_ma5": ("5-day dispersion average", "market breadth",
                    "the smoothed spread of stock returns over the week"),
    "cs_tov_z60": ("60-day turnover z-score", "market breadth",
                   "trading activity versus its quarterly norm"),
}

FAMILY_FALLBACK = "the series"


def band_phrase(band: int) -> str:
    """Band k of the 32-day STFT = frequency bin k; period = 32/k days."""
    if band == 0:
        return "the overall level of the series (its average, not any rhythm)"
    period = 32.0 / band
    if period >= 24:
        return f"a very slow drift, month-scale (about a {period:.0f}-day cycle)"
    if period >= 12:
        return f"a slow multi-week rhythm (about a {period:.0f}-day cycle)"
    if period >= 7:
        return f"a weekly-scale rhythm (about a {period:.0f}-day cycle)"
    if period >= 4:
        return f"a fast multi-day rhythm (about a {period:.1f}-day cycle)"
    return f"a very fast alternation, nearly day-to-day (about a {period:.1f}-day cycle)"


def band_short(band: int) -> str:
    if band == 0:
        return "the overall level"
    period = 32.0 / band
    if period >= 24:
        return "the month-scale drift"
    if period >= 12:
        return "the multi-week rhythm"
    if period >= 7:
        return "the weekly-scale rhythm"
    if period >= 4:
        return "the multi-day rhythm"
    return "the day-to-day alternation"


CONFUSABLE = {
    "market breadth": [
        ("cs_pos_frac", "the fraction of stocks up"),
        ("cs_ret_median", "the median stock return"),
        ("cs_ret_mean", "the average stock return"),
        ("cs_n", "the number of traded stocks"),
    ],
    "sentiment": [
        ("s_sent", "same-day news sentiment"),
        ("s_ma5", "the 5-day sentiment average"),
        ("s_ma20", "the 20-day sentiment average"),
    ],
    "momentum": [
        ("p_ret1", "yesterday's return"),
        ("p_mom5", "5-day momentum"),
        ("p_rsi14", "14-day RSI"),
    ],
}

BANNED_PHRASES = ["caused", "causes", "drove the market", "because of",
                  "the reason the market", "impact on the market"]
