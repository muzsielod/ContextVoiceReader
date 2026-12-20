using System.Diagnostics;
using System.IO;
using System.Windows;

namespace ContextVoiceReader;

public partial class MainWindow
{
    private bool _mossV15Preparing;
    private bool _completeValidationRunning;
    private string _lastCompleteValidationReportPath = "";

    private void InitializeCompleteVoiceValidation()
    {
        LocalV15SetupStatusText.Text =
            $"TTS: {_mossV15.GetStatusText()}\nASR: {_offlineSpeechRecognition.GetStatusText()}";
        PrepareLocalV15Button.Content = _mossV15.IsPrepared && _offlineSpeechRecognition.IsPrepared
            ? "Both local engines are prepared"
            : "Prepare v1.5 TTS + offline Whisper";
        CompleteValidationReportPathText.Text = "";
        OpenCompleteValidationReportButton.IsEnabled = false;
        UpdateCompleteVoiceValidationAvailability();
    }

    private void AppendLocalV15SetupLog(string line)
    {
        if (string.IsNullOrWhiteSpace(line)) return;
        _ = Dispatcher.BeginInvoke(new Action(() =>
        {
            LocalV15SetupLogText.AppendText(line + Environment.NewLine);
            LocalV15SetupLogText.ScrollToEnd();
        }));
    }

    private void UpdateCompleteVoiceValidationAvailability()
    {
        var busy = _mossV15Preparing || _completeValidationRunning ||
                   _batchRunning || _speechRecognitionPreparing || _speechRecognitionRunning || _voiceTrainingBusy;

        PrepareLocalV15Button.IsEnabled = !busy &&
            (!_mossV15.IsPrepared || !_offlineSpeechRecognition.IsPrepared);
        PrepareLocalV15Button.Content =
            _mossV15.IsPrepared && _offlineSpeechRecognition.IsPrepared
                ? "Both local engines are prepared"
                : "Prepare v1.5 TTS + offline Whisper";

        CompleteVoiceValidationButton.IsEnabled = !busy &&
            _mossV15.IsPrepared && _offlineSpeechRecognition.IsPrepared;
    }

    private async void PrepareLocalV15_Click(object sender, RoutedEventArgs e)
    {
        if (_mossV15Preparing || _completeValidationRunning || _batchRunning ||
            _speechRecognitionPreparing || _speechRecognitionRunning || _voiceTrainingBusy)
            return;

        _mossV15Preparing = true;
        PrepareLocalV15Button.IsEnabled = false;
        CompleteVoiceValidationButton.IsEnabled = false;
        LocalV15SetupProgress.Visibility = Visibility.Visible;
        LocalV15SetupProgress.IsIndeterminate = true;
        LocalV15SetupLogText.Clear();
        LocalV15SetupStatusText.Text =
            "Preparing the local v1.5 synthesizer and offline recognizer. Public model files only are downloaded; your voice recordings are not used in setup.";

        try
        {
            if (!_mossV15.IsPrepared)
            {
                AppendLocalV15SetupLog("Preparing MOSS-TTS-Local-Transformer v1.5 Q8 runtime...");
                await _mossV15.PrepareAsync(AppendLocalV15SetupLog);
                AppendLocalV15SetupLog("MOSS v1.5 model and Windows runtime verified.");
            }
            else
            {
                AppendLocalV15SetupLog("MOSS v1.5 model/runtime already installed; verification passed.");
            }

            if (!_offlineSpeechRecognition.IsPrepared)
            {
                AppendLocalV15SetupLog("Preparing offline Whisper large-v3-turbo CPU INT8 recognizer...");
                await _offlineSpeechRecognition.PrepareAsync(AppendLocalV15SetupLog);
                AppendLocalV15SetupLog("Offline Whisper model/runtime verified.");
            }
            else
            {
                AppendLocalV15SetupLog("Offline Whisper model/runtime already installed; verification passed.");
            }

            LocalV15SetupStatusText.Text =
                $"TTS: {_mossV15.GetStatusText()}\nASR: {_offlineSpeechRecognition.GetStatusText()}";
            AppendLocalV15SetupLog("Both local engines are ready. You can now run the complete validation.");
        }
        catch (Exception ex)
        {
            LocalV15SetupStatusText.Text =
                "Local setup did not complete. Existing recordings were not changed or uploaded.\n" + ex.Message;
            AppendLocalV15SetupLog(ex.ToString());
            MessageBox.Show(this,
                "The local v1.5 validation runtime could not be prepared.\n\n" + ex.Message +
                "\n\nYour original WAV files were not changed or uploaded.",
                "Local validation setup failed",
                MessageBoxButton.OK,
                MessageBoxImage.Error);
        }
        finally
        {
            _mossV15Preparing = false;
            LocalV15SetupProgress.IsIndeterminate = false;
            LocalV15SetupProgress.Visibility = Visibility.Collapsed;
            UpdateCompleteVoiceValidationAvailability();
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void RunCompleteVoiceValidation_Click(object sender, RoutedEventArgs e)
    {
        if (_mossV15Preparing || _completeValidationRunning || _batchRunning ||
            _speechRecognitionPreparing || _speechRecognitionRunning || _voiceTrainingBusy)
            return;

        if (!_mossV15.IsPrepared || !_offlineSpeechRecognition.IsPrepared)
        {
            LocalV15SetupStatusText.Text =
                "Prepare both the MOSS v1.5 synthesizer and offline Whisper before starting validation.";
            UpdateCompleteVoiceValidationAvailability();
            return;
        }

        _completeValidationRunning = true;
        CompleteValidationProgress.Visibility = Visibility.Visible;
        CompleteValidationProgress.IsIndeterminate = true;
        CompleteValidationStatusText.Text =
            "Starting complete bilingual validation. The local TTS model will load once, then process all 47 prompts.";
        CompleteValidationReportPathText.Text = "";
        OpenCompleteValidationReportButton.IsEnabled = false;
        LocalV15SetupLogText.Clear();
        UpdateCompleteVoiceValidationAvailability();

        GenerateSpeechButton.IsEnabled = false;
        StartBatchButton.IsEnabled = false;
        AnalyzeGeneratedAudioButton.IsEnabled = false;
        RunOfflineSpeechRecognitionButton.IsEnabled = false;
        PrepareOfflineSpeechRecognitionButton.IsEnabled = false;

        try
        {
            var result = await _completeVoiceValidation.RunAsync(AppendLocalV15SetupLog);
            _lastCompleteValidationReportPath = result.HtmlReportPath;
            CompleteValidationStatusText.Text =
                $"Validation complete: {result.TotalPrompts} prompts — {result.Passed} PASS, {result.Review} REVIEW, {result.Failed} FAIL. " +
                $"TTS generation time: {result.GenerationElapsed:hh\\:mm\\:ss}.";
            CompleteValidationReportPathText.Text =
                $"HTML report: {result.HtmlReportPath}\nCSV report: {result.CsvReportPath}\nJSON report: {result.JsonReportPath}" +
                (string.IsNullOrWhiteSpace(result.AsrCsvReportPath) ? "" : $"\nWhisper report: {result.AsrCsvReportPath}");
            OpenCompleteValidationReportButton.IsEnabled = File.Exists(result.HtmlReportPath);
            AppendLocalV15SetupLog("Complete validation finished.");
        }
        catch (OperationCanceledException)
        {
            CompleteValidationStatusText.Text =
                "Validation was cancelled. Completed WAVs and logs were retained locally; original recordings were not changed.";
        }
        catch (Exception ex)
        {
            CompleteValidationStatusText.Text =
                "Complete validation failed. Existing recordings were not changed or uploaded. " + ex.Message;
            AppendLocalV15SetupLog(ex.ToString());
            MessageBox.Show(this,
                "Complete voice validation could not finish.\n\n" + ex.Message +
                "\n\nAny generated WAVs and diagnostic output remain local. Original recordings were not modified.",
                "Voice validation failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _completeValidationRunning = false;
            CompleteValidationProgress.IsIndeterminate = false;
            CompleteValidationProgress.Visibility = Visibility.Collapsed;
            GenerateSpeechButton.IsEnabled = _localModel.IsPrepared;
            StartBatchButton.IsEnabled = _localModel.IsPrepared;
            AnalyzeGeneratedAudioButton.IsEnabled = true;
            UpdateSpeechRecognitionAvailability();
            UpdateCompleteVoiceValidationAvailability();
            UpdateVoiceTrainingAvailability();
        }
    }

    private void OpenCompleteValidationReport_Click(object sender, RoutedEventArgs e)
    {
        var path = _lastCompleteValidationReportPath;
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            MessageBox.Show(this, "Run complete voice validation first to create the HTML report.",
                "Validation report not found", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
    }
}
