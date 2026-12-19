using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Windows;

using ContextVoiceReader.Models;
using ContextVoiceReader.Services;

namespace ContextVoiceReader;

public partial class MainWindow
{
    private readonly ObservableCollection<SpeechRecognitionResult> _speechRecognitionResults = [];
    private readonly OfflineSpeechRecognitionService _offlineSpeechRecognition = new();
    private bool _speechRecognitionPreparing;
    private bool _speechRecognitionRunning;

    private void InitializeOfflineSpeechRecognition()
    {
        SpeechRecognitionResultsGrid.ItemsSource = _speechRecognitionResults;
        OfflineSpeechRecognitionSetupStatusText.Text = _offlineSpeechRecognition.GetStatusText();
        PrepareOfflineSpeechRecognitionButton.Content = _offlineSpeechRecognition.IsPrepared
            ? "Offline recognizer prepared"
            : "Prepare offline speech recognition";
        UpdateSpeechRecognitionAvailability();
    }

    private void UpdateSpeechRecognitionAvailability()
    {
        var hasPairs = _generatedQualityItems.Any(item =>
            !string.IsNullOrWhiteSpace(item.ExpectedText) &&
            !string.IsNullOrWhiteSpace(item.ReferenceAudioPath) &&
            File.Exists(item.ReferenceAudioPath) &&
            File.Exists(item.FullPath));

        PrepareOfflineSpeechRecognitionButton.IsEnabled =
            !_speechRecognitionPreparing && !_speechRecognitionRunning &&
            !_batchRunning && !_completeValidationRunning && !_voiceTrainingBusy && !_offlineSpeechRecognition.IsPrepared;

        RunOfflineSpeechRecognitionButton.IsEnabled =
            !_speechRecognitionPreparing && !_speechRecognitionRunning &&
            !_batchRunning && !_completeValidationRunning && !_voiceTrainingBusy && _offlineSpeechRecognition.IsPrepared && hasPairs;

        PrepareOfflineSpeechRecognitionButton.Content = _offlineSpeechRecognition.IsPrepared
            ? "Offline recognizer prepared"
            : "Prepare offline speech recognition";
    }

    private void ClearOfflineSpeechRecognitionResults()
    {
        _speechRecognitionResults.Clear();
        SpeechRecognitionResultsGrid.SelectedItem = null;
        OfflineSpeechRecognitionReportPathText.Text = "";
        UpdateSpeechRecognitionSelection();
        UpdateSpeechRecognitionAvailability();
    }

    private async void PrepareOfflineSpeechRecognition_Click(object sender, RoutedEventArgs e)
    {
        if (_speechRecognitionPreparing || _speechRecognitionRunning || _batchRunning || _completeValidationRunning || _voiceTrainingBusy)
            return;

        if (!_localModel.IsPrepared)
        {
            MessageBox.Show(this,
                "Prepare the MOSS-TTS-Nano local runtime first. Offline Whisper uses its private Python 3.12 runtime installation.",
                "Prepare local model first",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
            return;
        }

        _speechRecognitionPreparing = true;
        PrepareOfflineSpeechRecognitionButton.IsEnabled = false;
        RunOfflineSpeechRecognitionButton.IsEnabled = false;
        OfflineAsrProgressBar.Visibility = Visibility.Visible;
        OfflineAsrProgressBar.IsIndeterminate = true;
        OfflineSpeechRecognitionSetupStatusText.Text =
            "Installing faster-whisper and downloading the multilingual 1.62 GB model…";
        OfflineSpeechRecognitionStatusText.Text =
            "Setting up offline CPU speech recognition. Your recordings are not used in setup.";

        try
        {
            await _offlineSpeechRecognition.PrepareAsync(line =>
            {
                _ = Dispatcher.BeginInvoke(new Action(() =>
                {
                    if (!string.IsNullOrWhiteSpace(line))
                    {
                        OfflineSpeechRecognitionStatusText.Text = line;
                    }
                }));
            });

            OfflineSpeechRecognitionSetupStatusText.Text = _offlineSpeechRecognition.GetStatusText();
            OfflineSpeechRecognitionStatusText.Text =
                "Offline Whisper is ready. Run the generated-audio scan, then compare the matched original/generated pairs.";
        }
        catch (Exception ex)
        {
            OfflineSpeechRecognitionSetupStatusText.Text = "Offline speech-recognition setup failed.";
            OfflineSpeechRecognitionStatusText.Text = ex.Message;
            MessageBox.Show(this,
                "Offline speech-recognition setup failed. Your voice recordings were not changed or uploaded.\n\n" + ex.Message,
                "Whisper setup failed",
                MessageBoxButton.OK,
                MessageBoxImage.Error);
        }
        finally
        {
            _speechRecognitionPreparing = false;
            OfflineAsrProgressBar.IsIndeterminate = false;
            OfflineAsrProgressBar.Visibility = Visibility.Collapsed;
            UpdateSpeechRecognitionAvailability();
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void RunOfflineSpeechRecognition_Click(object sender, RoutedEventArgs e)
    {
        if (_speechRecognitionPreparing || _speechRecognitionRunning || _batchRunning || _completeValidationRunning || _voiceTrainingBusy)
            return;

        if (!_offlineSpeechRecognition.IsPrepared)
        {
            OfflineSpeechRecognitionStatusText.Text = "Prepare offline speech recognition first.";
            UpdateSpeechRecognitionAvailability();
            return;
        }

        var pairs = _generatedQualityItems
            .Where(item =>
                !string.IsNullOrWhiteSpace(item.ExpectedText) &&
                !string.IsNullOrWhiteSpace(item.ReferenceAudioPath) &&
                File.Exists(item.ReferenceAudioPath) &&
                File.Exists(item.FullPath))
            .ToArray();

        if (pairs.Length == 0)
        {
            OfflineSpeechRecognitionStatusText.Text =
                "No matched original/generated batch pairs are available. Run Analyze generated WAVs first.";
            UpdateSpeechRecognitionAvailability();
            return;
        }

        _speechRecognitionRunning = true;
        _speechRecognitionResults.Clear();
        OfflineSpeechRecognitionReportPathText.Text = "";
        UpdateSpeechRecognitionSelection();
        UpdateSpeechRecognitionAvailability();
        OfflineAsrProgressBar.Visibility = Visibility.Visible;
        OfflineAsrProgressBar.IsIndeterminate = true;
        OfflineSpeechRecognitionStatusText.Text =
            $"Starting local Whisper comparison for {pairs.Length} matched prompts ({pairs.Length * 2} WAV files)…";

        try
        {
            var run = await _offlineSpeechRecognition.ComparePairsAsync(pairs, line =>
            {
                _ = Dispatcher.BeginInvoke(new Action(() =>
                {
                    if (!string.IsNullOrWhiteSpace(line))
                    {
                        OfflineSpeechRecognitionStatusText.Text = line;
                    }
                }));
            });

            foreach (var item in run.Results)
                _speechRecognitionResults.Add(item);

            var referenceErrors = run.Results.Count(item =>
                !string.IsNullOrWhiteSpace(item.ReferenceError));
            var generatedErrors = run.Results.Count(item =>
                !string.IsNullOrWhiteSpace(item.GeneratedError));
            var transcribedPairs = run.Results.Count(item =>
                string.IsNullOrWhiteSpace(item.ReferenceError) &&
                string.IsNullOrWhiteSpace(item.GeneratedError));

            OfflineSpeechRecognitionStatusText.Text =
                $"Completed {transcribedPairs}/{run.Results.Count} original/generated pairs. " +
                $"File errors: {referenceErrors + generatedErrors}. WER/CER are automatic transcript comparisons, not a voice-similarity score.";
            OfflineSpeechRecognitionReportPathText.Text =
                $"Local CSV report: {run.CsvReportPath}\nFull transcript JSON: {run.JsonReportPath}";

            SpeechRecognitionResultsGrid.ItemsSource = _speechRecognitionResults;
            SpeechRecognitionResultsGrid.SelectedItem = _speechRecognitionResults.FirstOrDefault();
            UpdateSpeechRecognitionSelection();
        }
        catch (Exception ex)
        {
            OfflineSpeechRecognitionStatusText.Text =
                "Offline speech-recognition comparison failed. No audio was uploaded. " + ex.Message;
            MessageBox.Show(this,
                "Whisper could not complete the local transcript comparison. Your recordings were not uploaded or changed.\n\n" + ex.Message,
                "Speech-recognition comparison failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _speechRecognitionRunning = false;
            OfflineAsrProgressBar.IsIndeterminate = false;
            OfflineAsrProgressBar.Visibility = Visibility.Collapsed;
            UpdateSpeechRecognitionAvailability();
            UpdateVoiceTrainingAvailability();
        }
    }

    private void SpeechRecognitionResultsGrid_SelectionChanged(
        object sender,
        System.Windows.Controls.SelectionChangedEventArgs e) =>
        UpdateSpeechRecognitionSelection();

    private void UpdateSpeechRecognitionSelection()
    {
        if (SpeechRecognitionResultsGrid.SelectedItem is not SpeechRecognitionResult item)
        {
            SpeechRecognitionExpectedText.Text = "Expected prompt: —";
            SpeechRecognitionReferenceTranscriptText.Text = "";
            SpeechRecognitionGeneratedTranscriptText.Text = "";
            return;
        }

        SpeechRecognitionExpectedText.Text =
            $"{item.Language} / {item.PromptId}: {item.ExpectedText}";
        SpeechRecognitionReferenceTranscriptText.Text =
            string.IsNullOrWhiteSpace(item.ReferenceError)
                ? item.ReferenceTranscript
                : "TRANSCRIPTION ERROR: " + item.ReferenceError;
        SpeechRecognitionGeneratedTranscriptText.Text =
            string.IsNullOrWhiteSpace(item.GeneratedError)
                ? item.GeneratedTranscript
                : "TRANSCRIPTION ERROR: " + item.GeneratedError;
    }

    private void OpenSpeechRecognitionReportFolder_Click(object sender, RoutedEventArgs e)
    {
        var folder = _offlineSpeechRecognition.OutputDirectory;
        if (!Directory.Exists(folder))
        {
            MessageBox.Show(this,
                "Run the offline speech-recognition comparison first to create its report folder.",
                "No speech-recognition report yet",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
            return;
        }

        Process.Start(new ProcessStartInfo("explorer.exe", folder) { UseShellExecute = true });
    }
}
