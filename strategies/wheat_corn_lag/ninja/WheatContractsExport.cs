// WheatContractsExport.cs - NinjaTrader 8 indicator: downloads the history of every listed wheat contract month and
// writes one CSV per contract, for the Python month 1 / 2 / 3 curve (built by volume in Python).
//
// What it does: when added to a chart (any instrument - the chart's own data is not used) it asks NinjaTrader's
// historical data server for each contract in turn (ZW 03-21, ZW 05-21, ... ZW 12-<LastYear>), NOT merged with other
// months, and writes   <OutputFolder>\ZW_03-21_<interval>.csv   with one line per bar:
//     Minute bars: ts (UTC, the bar's START), open, high, low, close, volume
//     Day bars:    date (the trading date), open, high, low, close, volume
// Contracts are requested one after another (the next starts when the previous has been written). Progress and any
// contract the server has no data for are printed in the NinjaScript Output window (New > NinjaScript Output).
// It runs once each time the indicator is (re)loaded, overwriting the files. It never trades and draws nothing.
//
// Set-up (once):
//   1. Copy into Documents\NinjaTrader 8\bin\Custom\Indicators\ and press F5 in the NinjaScript Editor to compile.
//   2. Open any chart (e.g. ZW front, Daily), add the indicator "WheatContractsExport", set the properties, OK.
//   3. Watch NinjaScript Output until "all done". Then remove the indicator (it would download again on reload).
// Start with Interval "Day": it is small and shows how far back the server goes. Then run "Minute" if wanted.
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;

namespace NinjaTrader.NinjaScript.Indicators
{
    public class WheatContractsExport : Indicator
    {
        private readonly List<string> contracts = new List<string>();
        private int next;
        private bool started;

        [Display(Name = "Root symbol", Order = 1, GroupName = "Export")]
        public string Root { get; set; }

        [Display(Name = "Contract months (MM, comma separated)", Order = 2, GroupName = "Export")]
        public string Months { get; set; }

        [Display(Name = "First expiry year", Order = 3, GroupName = "Export")]
        public int FirstYear { get; set; }

        [Display(Name = "Last expiry year", Order = 4, GroupName = "Export")]
        public int LastYear { get; set; }

        [Display(Name = "Interval: Day or Minute", Order = 5, GroupName = "Export")]
        public string Interval { get; set; }

        [Display(Name = "Months of history before each expiry", Order = 6, GroupName = "Export")]
        public int MonthsBack { get; set; }

        [Display(Name = "Output folder", Order = 7, GroupName = "Export")]
        public string OutputFolder { get; set; }

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "WheatContractsExport";
                Description = "Downloads every listed wheat contract (not merged) and writes one CSV per contract.";
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                Root = "ZW";
                Months = "03,05,07,09,12";                              // H, K, N, U, Z
                FirstYear = 2021;
                LastYear = DateTime.Now.Year + 1;
                Interval = "Day";
                MonthsBack = 18;                                         // a contract trades ~18 months before expiry
                OutputFolder = @"C:\Users\Amin\PycharmProjects\PythonProject1\data\raw\ninja\wheat_contracts";
            }
            else if (State == State.DataLoaded && !started)
            {
                started = true;
                for (int year = FirstYear; year <= LastYear; year++)
                    foreach (string month in Months.Split(','))
                        contracts.Add(Root + " " + month.Trim() + "-" + (year % 100).ToString("00"));
                Directory.CreateDirectory(OutputFolder);
                Print("WheatContractsExport: " + contracts.Count + " contracts, " + Interval + " bars -> " + OutputFolder);
                RequestNext();
            }
        }

        protected override void OnBarUpdate() { }

        // one contract at a time: the callback of each request starts the next one
        private void RequestNext()
        {
            if (next >= contracts.Count)
            {
                Print("WheatContractsExport: all done");
                return;
            }
            string name = contracts[next++];
            Instrument instrument = Instrument.GetInstrument(name);
            if (instrument == null || instrument.Expiry == DateTime.MinValue)
            {
                Print("  " + name + ": not a known instrument, skipped");
                RequestNext();
                return;
            }
            DateTime to = instrument.Expiry.AddDays(1) < DateTime.Now ? instrument.Expiry.AddDays(1) : DateTime.Now;
            DateTime from = instrument.Expiry.AddMonths(-MonthsBack);
            bool daily = Interval.Trim().ToLower().StartsWith("d");
            BarsRequest request = new BarsRequest(instrument, from, to)
            {
                BarsPeriod = new BarsPeriod { BarsPeriodType = daily ? BarsPeriodType.Day : BarsPeriodType.Minute, Value = 1 },
                TradingHours = instrument.MasterInstrument.TradingHours,
                MergePolicy = MergePolicy.DoNotMerge                     // this contract only, never the next month
            };
            request.Request((done, error, message) =>
            {
                try
                {
                    if (error != ErrorCode.NoError)
                        Print("  " + name + ": " + error + " " + message);
                    else if (done.Bars.Count == 0)
                        Print("  " + name + ": no data on the server");
                    else
                        Write(name, done.Bars, daily);
                }
                catch (Exception e)
                {
                    Print("  " + name + ": " + e.Message);
                }
                finally
                {
                    done.Dispose();
                    RequestNext();
                }
            });
        }

        private void Write(string name, Bars bars, bool daily)
        {
            CultureInfo c = CultureInfo.InvariantCulture;                // always "." as decimal point
            string file = Path.Combine(OutputFolder, name.Replace(' ', '_') + (daily ? "_1day.csv" : "_1min.csv"));
            using (StreamWriter writer = new StreamWriter(file, false))
            {
                writer.WriteLine((daily ? "date" : "ts") + ",open,high,low,close,volume");
                for (int i = 0; i < bars.Count; i++)
                {
                    // NinjaTrader stamps a bar with its CLOSE in the platform's time zone; minute rows get the START in UTC
                    string stamp = daily
                        ? bars.GetTime(i).ToString("yyyy-MM-dd", c)
                        : TimeZoneInfo.ConvertTimeToUtc(bars.GetTime(i), Core.Globals.GeneralOptions.TimeZoneInfo)
                              .AddMinutes(-1).ToString("yyyy-MM-dd HH:mm:ss", c) + "+00:00";
                    writer.WriteLine(string.Join(",", stamp, bars.GetOpen(i).ToString(c), bars.GetHigh(i).ToString(c),
                                                 bars.GetLow(i).ToString(c), bars.GetClose(i).ToString(c),
                                                 bars.GetVolume(i).ToString(c)));
                }
            }
            Print("  " + name + ": " + bars.Count + " bars, " + bars.GetTime(0).ToString("yyyy-MM-dd", c) + " .. "
                  + bars.GetTime(bars.Count - 1).ToString("yyyy-MM-dd", c));
        }
    }
}
