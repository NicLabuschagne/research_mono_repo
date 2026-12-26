// BeanFeedExport.cs - NinjaTrader 8 indicator: writes 1-minute ZS / ZM / ZL bars to a CSV for the Python terminal.
//
// What it does: on a 1-minute ZS chart it also loads ZM and ZL (same expiry month by default). For every minute
// where ALL THREE have a bar (the research file is built the same way), it writes one line:
//     ts (UTC, the minute's START), ZS_open .. ZS_volume, ZM_open .. ZM_volume, ZL_open .. ZL_volume
// On start it rewrites the file with all the history loaded on the chart, then appends each new minute.
// It never trades and draws nothing.
//
// Set-up (once):
//   1. NinjaTrader: New > NinjaScript Editor > Indicators > right-click > New Indicator... or copy this file into
//      Documents\NinjaTrader 8\bin\Custom\Indicators\ and press F5 in the NinjaScript Editor to compile.
//   2. Open a chart: ZS front contract (e.g. ZS 01-27), 1 Minute, Days to load 120, Trading hours "CME US Grain"
//      (or <Use instrument settings>). Tools > Options > Market data > Merge policy: "Merge non back adjusted"
//      (Python back-adjusts at the rolls itself).
//   3. Add the indicator "BeanFeedExport" to that chart. Leave the chart open while the terminal runs.
//   At a roll: change the chart to the new ZS contract and set Meal / Oil contract if their month differs.
using System;
using System.ComponentModel.DataAnnotations;
using System.Globalization;
using System.IO;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;

namespace NinjaTrader.NinjaScript.Indicators
{
    public class BeanFeedExport : Indicator
    {
        private StreamWriter writer;
        private DateTime lastWritten = DateTime.MinValue;

        [Display(Name = "Output file", Order = 1, GroupName = "Export")]
        public string OutputFile { get; set; }

        [Display(Name = "Meal contract (blank = same month as ZS)", Order = 2, GroupName = "Export")]
        public string MealContract { get; set; }

        [Display(Name = "Oil contract (blank = same month as ZS)", Order = 3, GroupName = "Export")]
        public string OilContract { get; set; }

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "BeanFeedExport";
                Description = "Writes 1-minute ZS / ZM / ZL bars to a CSV for the Python bean fair value card.";
                Calculate = Calculate.OnBarClose;
                IsOverlay = true;
                OutputFile = @"C:\Users\Amin\PycharmProjects\PythonProject1\data\raw\ninja\beans_1min.csv";
                MealContract = "";
                OilContract = "";
            }
            else if (State == State.Configure)
            {
                string month = Instrument.Expiry.ToString("MM-yy");                    // "01-27" from ZS 01-27
                AddDataSeries(string.IsNullOrWhiteSpace(MealContract) ? "ZM " + month : MealContract, BarsPeriodType.Minute, 1);
                AddDataSeries(string.IsNullOrWhiteSpace(OilContract) ? "ZL " + month : OilContract, BarsPeriodType.Minute, 1);
            }
            else if (State == State.DataLoaded)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(OutputFile));
                // FileShare.Read: Python can read the file while it is being written
                writer = new StreamWriter(new FileStream(OutputFile, FileMode.Create, FileAccess.Write, FileShare.Read));
                writer.WriteLine("ts,ZS_open,ZS_high,ZS_low,ZS_close,ZS_volume,ZM_open,ZM_high,ZM_low,ZM_close,ZM_volume,"
                                 + "ZL_open,ZL_high,ZL_low,ZL_close,ZL_volume");
            }
            else if (State == State.Realtime && writer != null)
            {
                writer.Flush();                                                          // history is all written
            }
            else if (State == State.Terminated && writer != null)
            {
                writer.Dispose();
                writer = null;
            }
        }

        protected override void OnBarUpdate()
        {
            // act once per minute, on the last series to close that minute, when all three have a bar for it
            if (writer == null || CurrentBars[0] < 0 || CurrentBars[1] < 0 || CurrentBars[2] < 0)
                return;
            DateTime close = Times[0][0];
            if (Times[1][0] != close || Times[2][0] != close || close <= lastWritten)
                return;
            lastWritten = close;

            // NinjaTrader stamps a bar with its CLOSE time in the platform's time zone; Python wants the START in UTC
            DateTime start = TimeZoneInfo.ConvertTimeToUtc(close, Core.Globals.GeneralOptions.TimeZoneInfo).AddMinutes(-1);
            writer.WriteLine(string.Join(",", start.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture) + "+00:00",
                                         Leg(0), Leg(1), Leg(2)));
            if (State == State.Realtime)
                writer.Flush();
        }

        private string Leg(int series)
        {
            CultureInfo c = CultureInfo.InvariantCulture;                              // always "." as decimal point
            return string.Join(",", Opens[series][0].ToString(c), Highs[series][0].ToString(c), Lows[series][0].ToString(c),
                               Closes[series][0].ToString(c), Volumes[series][0].ToString(c));
        }
    }
}
