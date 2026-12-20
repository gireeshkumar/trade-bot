import pandas as pd

from backtest.check_nse import compare, daily_from_minutes, flag_days, load_nse


def _minutes(date, prices):
    idx = pd.date_range(f"{date} 09:15", periods=len(prices), freq="1min", tz="Asia/Kolkata")
    return pd.DataFrame({"open": prices, "high": prices, "low": prices, "close": prices}, index=idx)


def test_daily_compare_and_flags(tmp_path):
    df1 = pd.concat([_minutes("2024-01-02", [100.0, 105.0, 99.0, 101.0]),
                     _minutes("2024-01-03", [200.0, 230.0, 198.0, 201.0])])
    mins = daily_from_minutes(df1)
    assert mins.loc["2024-01-02", ["open", "high", "low", "close"]].tolist() == [100, 105, 99, 101]
    hdr = "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value\n"
    (tmp_path / "ind_close_all_02012024.csv").write_text(hdr + "Nifty 50,02-01-2024,100,105,99,101\n")
    (tmp_path / "ind_close_all_03012024.csv").write_text(hdr + "Nifty 50,03-01-2024,200,205,198,201\n")
    nse = load_nse(list(mins.index), nse_dir=tmp_path, fetch=False)
    j = compare(mins, nse)
    assert j.loc["2024-01-02", "d_high"] == 0
    f = flag_days(j)
    assert not f.loc["2024-01-02"].any()
    assert f.loc["2024-01-03", "spurious"]  # 230 tick above NSE's 205 high
