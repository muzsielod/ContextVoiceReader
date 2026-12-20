using System.IO;
using System.Windows;

namespace ContextVoiceReader;

public partial class MainWindow
{
    // Keep the retired MOSS service only for its narrowly scoped cleanup action.
    private readonly Services.MossVoiceTrainingService _voiceTraining = new();
    private readonly Services.MmsVitsService _mmsVits = new();
    private readonly Services.MmsVitsPersonalVoiceService _mmsVitsPersonalVoice = new();
    private bool _voiceTrainingBusy;

    private void InitializeVoiceTraining()
    {
        MmsVitsRuntimeStatusText.Text = _mmsVits.GetStatusText();
        MmsVitsDatasetStatusText.Text =
            "The local Hungarian recording manifest has not been screened for personal-voice training yet.";
        MmsVitsStatusText.Text = _mmsVits.IsPrepared
            ? "Ready for an offline CPU baseline test. This is the generic base voice, not your personal voice."
            : "Prepare the two public MMS-VITS checkpoints to begin. No training is started by setup.";
        MmsVitsBenchmarkStatusText.Text = "No MMS-VITS CPU benchmark has been run yet.";
        MmsVitsPersonalVoiceStatusText.Text = _mmsVitsPersonalVoice.IsPrepared
            ? "The isolated CPU training environment is already installed. Start the automatic pipeline when ready."
            : "One click will screen the local Hungarian recordings, prepare a private training dataset, fine-tune the Hungarian voice and validate held-out speech.";
        MmsVitsOutputPathText.Text = _mmsVits.OutputRoot;

        MossLegacyCleanupStatusText.Text = _voiceTraining.HasCleanupTargets
            ? "Some files from the retired MOSS training experiment are still present."
            : "No files remain in the retired MOSS training-only cleanup locations.";

        UpdateVoiceTrainingAvailability();
    }

    private void AppendMmsVitsLog(string line)
    {
        if (string.IsNullOrWhiteSpace(line)) return;
        _ = Dispatcher.BeginInvoke(new Action(() =>
        {
            MmsVitsLogText.AppendText(line + Environment.NewLine);
            MmsVitsLogText.ScrollToEnd();
        }));
    }

    private void UpdateVoiceTrainingAvailability()
    {
        var externalBusy = _mossV15Preparing || _completeValidationRunning ||
                          _batchRunning || _speechRecognitionPreparing || _speechRecognitionRunning;
        var available = !_voiceTrainingBusy && !externalBusy;

        PrepareMmsVitsButton.IsEnabled = available && !_mmsVits.IsPrepared;
        PrepareMmsVitsButton.Content = _mmsVits.IsPrepared
            ? "MMS-VITS runtime and models ready"
            : "Prepare local CPU runtime + models";
        RunMmsVitsBenchmarkButton.IsEnabled = available && _mmsVits.IsPrepared;
        AnalyzeMmsVitsDatasetButton.IsEnabled = available;
        CreatePersonalVoiceModelsButton.IsEnabled = available;
        CreatePersonalVoiceModelsButton.Content = _mmsVitsPersonalVoice.IsRunning
            ? "Creating local voice models..."
            : "Create my Hungarian voice model automatically";
        MmsVitsOpenResultsButton.IsEnabled = !_voiceTrainingBusy;
        MossLegacyCleanupButton.IsEnabled = available && _voiceTraining.HasCleanupTargets;

        var synthesisAvailable = !_voiceTrainingBusy && !_completeValidationRunning &&
                                 !_batchRunning && !_mossV15Preparing &&
                                 !_speechRecognitionPreparing && !_speechRecognitionRunning;
        GenerateSpeechButton.IsEnabled = synthesisAvailable && _localModel.IsPrepared;
        StartBatchButton.IsEnabled = synthesisAvailable && _localModel.IsPrepared;
        AnalyzeGeneratedAudioButton.IsEnabled = synthesisAvailable;

        UpdateSpeechRecognitionAvailability();
        UpdateCompleteVoiceValidationAvailability();
    }

    private async void PrepareMmsVits_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || _mmsVits.IsPrepared) return;

        var confirmation = MessageBox.Show(
            this,
            "This installs an isolated Python 3.12 + CPU-only PyTorch runtime and downloads two public MMS-VITS generator checkpoints:\\n\\n" +
            "• English: facebook/mms-tts-eng\\n" +
            "• Hungarian: facebook/mms-tts-hun\\n\\n" +
            "The model weights are about 145 MB each; Python/PyTorch and supporting packages require additional disk space. " +
            "The first setup needs an internet connection. Once installed, the benchmark runs offline.\\n\\n" +
            "This setup downloads public model/software files only. It does not read your WAV recordings, manifests or generated speech, and it does not upload voice data. " +
            "The checkpoints and any derived fine-tunes are CC BY-NC 4.0 (non-commercial use only).\\n\\nContinue?",
            "Prepare local MMS-VITS models",
            MessageBoxButton.YesNo,
            MessageBoxImage.Information);
        if (confirmation != MessageBoxResult.Yes) return;

        _voiceTrainingBusy = true;
        MmsVitsLogText.Clear();
        MmsVitsProgress.Visibility = Visibility.Visible;
        MmsVitsProgress.IsIndeterminate = true;
        MmsVitsStatusText.Text = "Installing the isolated CPU runtime and downloading the English and Hungarian public checkpoints...";
        UpdateVoiceTrainingAvailability();

        try
        {
            await _mmsVits.PrepareAsync(AppendMmsVitsLog);
            MmsVitsRuntimeStatusText.Text = _mmsVits.GetStatusText();
            MmsVitsStatusText.Text =
                "Both checkpoints are installed. Run the baseline benchmark next; no personal-voice training has been started.";
            AppendMmsVitsLog("Setup finished. Model inference will be forced offline and CPU-only.");
        }
        catch (Exception ex)
        {
            MmsVitsStatusText.Text =
                "MMS-VITS setup did not complete. Existing recordings and other model runtimes were not changed. " + ex.Message;
            AppendMmsVitsLog(ex.ToString());
            MessageBox.Show(
                this,
                "The local MMS-VITS runtime could not be prepared.\\n\\n" + ex.Message +
                "\\n\\nYour original voice recordings, manifests, Whisper and existing synthesis runtimes were not modified.",
                "MMS-VITS setup failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            MmsVitsProgress.IsIndeterminate = false;
            MmsVitsProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void RunMmsVitsBenchmark_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || !_mmsVits.IsPrepared) return;

        _voiceTrainingBusy = true;
        MmsVitsLogText.Clear();
        MmsVitsProgress.Visibility = Visibility.Visible;
        MmsVitsProgress.IsIndeterminate = true;
        MmsVitsStatusText.Text =
            "Running a local CPU-only baseline for both languages. The first model load can take longer than subsequent synthesis.";
        UpdateVoiceTrainingAvailability();

        try
        {
            var summary = await _mmsVits.RunBaselineBenchmarkAsync(AppendMmsVitsLog);
            MmsVitsStatusText.Text = summary;
            MmsVitsBenchmarkStatusText.Text = summary;
            MmsVitsOutputPathText.Text = _mmsVits.LastResultsDirectory;
        }
        catch (Exception ex)
        {
            MmsVitsStatusText.Text = "The CPU baseline benchmark failed. No training was started. " + ex.Message;
            AppendMmsVitsLog(ex.ToString());
            MessageBox.Show(
                this,
                "The MMS-VITS baseline benchmark did not complete.\\n\\n" + ex.Message +
                "\\n\\nNo training was started and the downloaded base checkpoints remain unchanged.",
                "MMS-VITS benchmark failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            MmsVitsProgress.IsIndeterminate = false;
            MmsVitsProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void CreatePersonalVoiceModels_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || _mmsVitsPersonalVoice.IsRunning)
            return;

        _voiceTrainingBusy = true;
        MmsVitsLogText.Clear();
        MmsVitsProgress.Visibility = Visibility.Visible;
        MmsVitsProgress.IsIndeterminate = true;
        MmsVitsPersonalVoiceStatusText.Text =
            "Starting local automation: Hungarian source-audio and transcript audit → normalized 16 kHz copies → bounded Hungarian training → export and held-out speech check.";
        MmsVitsStatusText.Text = "Creating your local Hungarian voice model...";
        UpdateVoiceTrainingAvailability();

        try
        {
            var result = await _mmsVitsPersonalVoice.CreateModelsAutomaticallyAsync(
                _manifest,
                _mmsVits,
                _offlineSpeechRecognition,
                AppendMmsVitsLog);

            MmsVitsPersonalVoiceStatusText.Text = result.Summary;
            MmsVitsStatusText.Text = result.Summary;
            MmsVitsOutputPathText.Text = result.RunDirectory;
            AppendMmsVitsLog("Complete local run report: " + result.ReportPath);
            MessageBox.Show(
                this,
                result.Summary + "\n\nComplete report: " + result.ReportPath,
                "Automatic MMS-VITS voice run finished",
                MessageBoxButton.OK,
                result.Languages.Any(item => item.Status == "trained-and-exported")
                    ? MessageBoxImage.Information
                    : MessageBoxImage.Warning);
        }
        catch (Exception ex)
        {
            MmsVitsPersonalVoiceStatusText.Text =
                "The automatic pipeline stopped safely. No original recordings were modified or uploaded. " + ex.Message;
            MmsVitsStatusText.Text = MmsVitsPersonalVoiceStatusText.Text;
            AppendMmsVitsLog(ex.ToString());
            if (!string.IsNullOrWhiteSpace(_mmsVitsPersonalVoice.LastRunDirectory))
                MmsVitsOutputPathText.Text = _mmsVitsPersonalVoice.LastRunDirectory;
            MessageBox.Show(
                this,
                "The automated local voice-model run could not complete.\n\n" + ex.Message +
                "\n\nYour original recordings and the generic base checkpoints were not changed.",
                "MMS-VITS personal voice run stopped",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            MmsVitsProgress.IsIndeterminate = false;
            MmsVitsProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void AnalyzeMmsVitsDataset_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy) return;

        _voiceTrainingBusy = true;
        MmsVitsProgress.Visibility = Visibility.Visible;
        MmsVitsProgress.IsIndeterminate = true;
        MmsVitsDatasetStatusText.Text = "Checking the local manifest and reading WAV files without changing them...";
        UpdateVoiceTrainingAvailability();

        try
        {
            var readiness = await _mmsVits.AnalyzeDatasetReadinessAsync(_manifest, AppendMmsVitsLog);
            MmsVitsDatasetStatusText.Text = readiness.ToSummary();
            MmsVitsOutputPathText.Text = readiness.ReportPath;
        }
        catch (Exception ex)
        {
            MmsVitsDatasetStatusText.Text = "Dataset readiness analysis failed. The WAV files and manifest were not modified. " + ex.Message;
            AppendMmsVitsLog(ex.ToString());
            MessageBox.Show(
                this,
                "The local dataset readiness check failed.\\n\\n" + ex.Message +
                "\\n\\nNo recordings were modified or uploaded.",
                "Dataset readiness check failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            MmsVitsProgress.IsIndeterminate = false;
            MmsVitsProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private void OpenMmsVitsResults_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var folder = Directory.Exists(_mmsVitsPersonalVoice.LastRunDirectory)
                ? _mmsVitsPersonalVoice.LastRunDirectory
                : _mmsVits.LastResultsDirectory;
            if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
                folder = _mmsVits.OutputRoot;
            Directory.CreateDirectory(folder);
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("explorer.exe", folder)
            {
                UseShellExecute = true
            });
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, "Could not open the MMS-VITS results folder.\\n\\n" + ex.Message,
                "Open results folder failed", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    private async void CleanupLegacyMossTraining_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || _voiceTraining.IsBusy || !_voiceTraining.HasCleanupTargets)
            return;

        _voiceTrainingBusy = true;
        MmsVitsProgress.Visibility = Visibility.Visible;
        MmsVitsProgress.IsIndeterminate = true;
        MossLegacyCleanupStatusText.Text = "Previewing the exact retired MOSS training-only cleanup targets...";
        MmsVitsLogText.Clear();
        UpdateVoiceTrainingAvailability();

        string preview;
        try
        {
            preview = await _voiceTraining.PreviewCleanupAsync(AppendMmsVitsLog);
        }
        catch (Exception ex)
        {
            MossLegacyCleanupStatusText.Text = "Cleanup preview failed. No files were deleted. " + ex.Message;
            AppendMmsVitsLog(ex.ToString());
            MessageBox.Show(this, "MOSS cleanup preview failed. No files were deleted.\\n\\n" + ex.Message,
                "Cleanup preview failed", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        finally
        {
            _voiceTrainingBusy = false;
            MmsVitsProgress.IsIndeterminate = false;
            MmsVitsProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }

        if (!_voiceTraining.HasCleanupTargets)
        {
            MossLegacyCleanupStatusText.Text = "No retired MOSS training-only files remain.";
            return;
        }

        var confirmation = MessageBox.Show(
            this,
            "The read-only preview found these retired training-only targets:\\n\\n" + preview +
            "\\nThis action removes only the dedicated MOSS training runtime and VoiceData\\\\Training workspace. " +
            "It does not remove original recordings, generated speech, Whisper, Nano, the Q8 inference model or MMS-VITS files.\\n\\nDelete these targets?",
            "Confirm retired MOSS cleanup",
            MessageBoxButton.YesNo,
            MessageBoxImage.Warning);
        if (confirmation != MessageBoxResult.Yes)
        {
            MossLegacyCleanupStatusText.Text = "Cleanup cancelled. No files were deleted.";
            return;
        }

        _voiceTrainingBusy = true;
        MmsVitsProgress.Visibility = Visibility.Visible;
        MmsVitsProgress.IsIndeterminate = true;
        UpdateVoiceTrainingAvailability();
        try
        {
            await _voiceTraining.CleanupTrainingArtifactsAsync(AppendMmsVitsLog);
            MossLegacyCleanupStatusText.Text = "The retired MOSS training runtime and workspace have been removed.";
        }
        catch (Exception ex)
        {
            MossLegacyCleanupStatusText.Text = "MOSS cleanup did not complete. " + ex.Message;
            AppendMmsVitsLog(ex.ToString());
            MessageBox.Show(this, "MOSS cleanup failed.\\n\\n" + ex.Message,
                "Cleanup failed", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            MmsVitsProgress.IsIndeterminate = false;
            MmsVitsProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }
}
