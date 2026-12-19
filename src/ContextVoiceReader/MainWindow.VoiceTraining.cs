using System.IO;
using System.Windows;
using System.Windows.Threading;

namespace ContextVoiceReader;

public partial class MainWindow
{
    private readonly Services.MossVoiceTrainingService _voiceTraining = new();
    private bool _voiceTrainingBusy;

    private void InitializeVoiceTraining()
    {
        VoiceTrainingRuntimeStatusText.Text = _voiceTraining.IsRuntimePrepared
            ? "Separate MOSS v1.5 CPU training runtime and pinned public weights are prepared."
            : "Training runtime is not installed. This is separate from the existing 9.1 GB Q8 inference runtime.";
        VoiceTrainingDatasetStatusText.Text = _voiceTraining.IsDatasetPrepared
            ? "A prepared bilingual dataset is available. You can resume training from its current checkpoint."
            : "No audio-code dataset is prepared yet.";
        VoiceTrainingStatusText.Text = _voiceTraining.GetStatusText();
        VoiceTrainingOutputPathText.Text = _voiceTraining.TrainingRoot;
        UpdateVoiceTrainingAvailability();
    }

    private void AppendVoiceTrainingLog(string line)
    {
        if (string.IsNullOrWhiteSpace(line)) return;
        _ = Dispatcher.BeginInvoke(new Action(() =>
        {
            VoiceTrainingLogText.AppendText(line + Environment.NewLine);
            VoiceTrainingLogText.ScrollToEnd();
        }));
    }

    private void UpdateVoiceTrainingAvailability()
    {
        var externalBusy = _mossV15Preparing || _completeValidationRunning ||
                          _batchRunning || _speechRecognitionPreparing || _speechRecognitionRunning;
        var available = !_voiceTrainingBusy && !externalBusy;
        // The 4B MOSS BF16 trainer is retired on this AVX2-only CPU. Keep its
        // controls disabled so this build cannot reinstall the failed 17.6 GB
        // training assets or accidentally launch another unusably slow run.
        VoiceTrainingPrepareRuntimeButton.IsEnabled = false;
        VoiceTrainingPrepareDatasetButton.IsEnabled = false;
        VoiceTrainingPreflightButton.IsEnabled = false;
        VoiceTrainingRunButton.IsEnabled = false;
        VoiceTrainingStopButton.IsEnabled = _voiceTraining.CanRequestStop;
        VoiceTrainingOpenFolderButton.IsEnabled = true;
        VoiceTrainingCleanupButton.IsEnabled = available && _voiceTraining.HasCleanupTargets;

        VoiceTrainingRuntimeStatusText.Text =
            "MOSS v1.5 CPU training is retired on this processor. The separate Q8 inference engine is not affected.";
        VoiceTrainingDatasetStatusText.Text =
            _voiceTraining.HasCleanupTargets
                ? "MOSS training-only files are present and can be removed below."
                : "No MOSS-only training data is present.";
        VoiceTrainingStatusText.Text =
            "No further MOSS training will be started on this PC. Use the cleanup action to reclaim the training-only disk space.";

        var synthesisAvailable = !_voiceTrainingBusy && !_completeValidationRunning &&
                                 !_batchRunning && !_mossV15Preparing &&
                                 !_speechRecognitionPreparing && !_speechRecognitionRunning;
        GenerateSpeechButton.IsEnabled = synthesisAvailable && _localModel.IsPrepared;
        StartBatchButton.IsEnabled = synthesisAvailable && _localModel.IsPrepared;
        AnalyzeGeneratedAudioButton.IsEnabled = synthesisAvailable;

        UpdateSpeechRecognitionAvailability();
        UpdateCompleteVoiceValidationAvailability();
    }

    private async void CleanupMossTrainingFiles_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || _voiceTraining.IsBusy || !_voiceTraining.HasCleanupTargets)
            return;

        string preview;
        _voiceTrainingBusy = true;
        VoiceTrainingLogText.Clear();
        VoiceTrainingProgress.Visibility = Visibility.Visible;
        VoiceTrainingProgress.IsIndeterminate = true;
        VoiceTrainingStatusText.Text = "Checking the exact MOSS-only cleanup targets and estimating their disk usage. No files will be deleted during this preview.";
        UpdateVoiceTrainingAvailability();
        try
        {
            preview = await _voiceTraining.PreviewCleanupAsync(AppendVoiceTrainingLog);
        }
        catch (Exception ex)
        {
            VoiceTrainingStatusText.Text = "The cleanup preview could not be completed. No files were deleted. " + ex.Message;
            AppendVoiceTrainingLog(ex.ToString());
            MessageBox.Show(
                this,
                "The MOSS cleanup preview failed. No files were deleted.\n\n" + ex.Message,
                "Cleanup preview failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            return;
        }
        finally
        {
            _voiceTrainingBusy = false;
            VoiceTrainingProgress.IsIndeterminate = false;
            VoiceTrainingProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }

        if (!_voiceTraining.HasCleanupTargets)
        {
            VoiceTrainingStatusText.Text = "No MOSS-only training files remain. Nothing was deleted.";
            return;
        }

        var confirmation = MessageBox.Show(
            this,
            "The following read-only preview identifies the exact cleanup targets and estimated reclaimable space:\n\n" +
            preview +
            "\nThis removes the entire retired training workspace at:\n%LOCALAPPDATA%\\ContextVoiceReader\\VoiceData\\Training\nand its dedicated runtime/cache at:\n%LOCALAPPDATA%\\ContextVoiceReader\\ModelRuntime\\MOSS-VoiceTraining\n\nYour 47 original WAV recordings under VoiceData\\imports, their language manifests, generated speech and reports, Whisper-ASR, MOSS-TTS-Nano and the separate Q8 OpenMOSS inference model are not targets. Other folders under VoiceData are left alone. Reparse-point links are removed as links and are never followed.\n\nProceed with permanent deletion?",
            "Confirm MOSS training cleanup",
            MessageBoxButton.YesNo,
            MessageBoxImage.Warning);
        if (confirmation != MessageBoxResult.Yes)
        {
            VoiceTrainingStatusText.Text = "Cleanup cancelled. No files were deleted.";
            return;
        }

        _voiceTrainingBusy = true;
        VoiceTrainingProgress.Visibility = Visibility.Visible;
        VoiceTrainingProgress.IsIndeterminate = true;
        VoiceTrainingStatusText.Text = "Removing the retired MOSS training runtime and all contents of its dedicated training workspace...";
        UpdateVoiceTrainingAvailability();

        var completed = false;
        try
        {
            await _voiceTraining.CleanupTrainingArtifactsAsync(AppendVoiceTrainingLog);
            completed = true;
            AppendVoiceTrainingLog("Cleanup completed. Original recordings and the separate inference/ASR runtimes were preserved.");
        }
        catch (Exception ex)
        {
            VoiceTrainingStatusText.Text = "The cleanup did not complete. Check the log; original recordings and other runtimes were not targeted. " + ex.Message;
            AppendVoiceTrainingLog(ex.ToString());
            MessageBox.Show(
                this,
                "MOSS training cleanup did not complete.\n\n" + ex.Message +
                "\n\nNo original WAV recordings, Whisper, MOSS-TTS-Nano or the Q8 inference model were included in the cleanup targets.",
                "Cleanup failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            VoiceTrainingProgress.IsIndeterminate = false;
            VoiceTrainingProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }

        if (completed)
        {
            VoiceTrainingRuntimeStatusText.Text = "The failed MOSS training runtime and all retired training workspace files have been removed.";
            VoiceTrainingDatasetStatusText.Text = "The entire retired VoiceData\\Training workspace and dedicated MOSS training runtime have been removed. Original WAV files remain.";
            VoiceTrainingStatusText.Text = "Cleanup completed. Your source recordings, MOSS Q8 inference runtime, MOSS-TTS-Nano and Whisper-ASR were preserved.";
            MessageBox.Show(
                this,
                "MOSS training cleanup completed.\n\nThe full VoiceData\\Training workspace and MOSS training runtime have been removed. Your original WAV recordings, generated speech/reports, Whisper, Nano and Q8 inference model were preserved. The training-only disk space has been reclaimed.",
                "Cleanup completed",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
        }
    }

    private async void PrepareVoiceTrainingRuntime_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || _voiceTraining.IsRuntimePrepared) return;

        var confirmation = MessageBox.Show(
            this,
            "This installs a separate CPU-only MOSS v1.5 training environment and downloads approximately 17.6 GB of public pretrained weights:\n\n" +
            "• MOSS-TTS-Local-Transformer v1.5 BF16 — approximately 9.12 GB\n" +
            "• MOSS Audio Tokenizer v2 — approximately 8.5 GB\n" +
            "• Private Python, PyTorch CPU, Transformers and PEFT dependencies\n\n" +
            "These files are separate from the existing Q8 inference model. Setup downloads public model/software files only; it does not read or upload your voice recordings.\n\n" +
            "Continue?",
            "Prepare local voice-training runtime",
            MessageBoxButton.YesNo,
            MessageBoxImage.Warning);
        if (confirmation != MessageBoxResult.Yes) return;

        _voiceTrainingBusy = true;
        VoiceTrainingLogText.Clear();
        VoiceTrainingProgress.Visibility = Visibility.Visible;
        VoiceTrainingProgress.IsIndeterminate = true;
        VoiceTrainingStatusText.Text = "Installing the isolated CPU training runtime and downloading pinned public model assets...";
        UpdateVoiceTrainingAvailability();

        try
        {
            await _voiceTraining.PrepareRuntimeAsync(AppendVoiceTrainingLog);
            VoiceTrainingRuntimeStatusText.Text = "Pinned MOSS v1.5 base model and audio-tokenizer assets are installed.";
            AppendVoiceTrainingLog("Running the CPU/RAM/BF16 preflight...");
            await _voiceTraining.RunPreflightAsync(AppendVoiceTrainingLog);
            VoiceTrainingStatusText.Text = "Runtime setup and CPU preflight completed. Prepare the local bilingual dataset next.";
            AppendVoiceTrainingLog("Training runtime setup completed. No user audio was uploaded.");
        }
        catch (Exception ex)
        {
            VoiceTrainingStatusText.Text =
                "Training runtime setup or preflight did not complete. Existing voice data and the inference runtime were not changed. " + ex.Message;
            AppendVoiceTrainingLog(ex.ToString());
            MessageBox.Show(
                this,
                "The local MOSS v1.5 training environment could not be fully prepared.\n\n" + ex.Message +
                "\n\nDownloaded public model files are retained locally and setup can be rerun. Your original WAV recordings were not changed or uploaded.",
                "Voice-training setup failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            VoiceTrainingProgress.IsIndeterminate = false;
            VoiceTrainingProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void PrepareVoiceTrainingDataset_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || !_voiceTraining.IsRuntimePrepared) return;

        var confirmation = MessageBox.Show(
            this,
            "This reads the indexed English and Hungarian WAV recordings locally, encodes them with MOSS Audio Tokenizer v2, and writes a local training dataset.\n\n" +
            "Original WAV files are read only and are not moved, modified or uploaded. The prepared audio-code dataset and transcript text remain under:\n" +
            _voiceTraining.TrainingRoot +
            "\n\nAll indexed recordings are included in this experimental dataset, including entries not yet marked approved. Review the transcripts and recordings before treating a resulting adapter as a finished voice.\n\nContinue?",
            "Prepare local voice-training dataset",
            MessageBoxButton.YesNo,
            MessageBoxImage.Warning);
        if (confirmation != MessageBoxResult.Yes) return;

        _voiceTrainingBusy = true;
        VoiceTrainingLogText.Clear();
        VoiceTrainingProgress.Visibility = Visibility.Visible;
        VoiceTrainingProgress.IsIndeterminate = true;
        VoiceTrainingStatusText.Text = "Encoding local recordings into MOSS audio codes. The codec is loaded on CPU and each WAV is processed separately.";
        UpdateVoiceTrainingAvailability();

        try
        {
            var result = await _voiceTraining.PrepareDatasetAsync(_manifest, AppendVoiceTrainingLog);
            VoiceTrainingDatasetStatusText.Text =
                $"Prepared {result.TotalCount} samples: {result.EnglishCount} English / {result.HungarianCount} Hungarian; " +
                $"{result.TrainingCount} training / {result.ValidationCount} validation.";
            VoiceTrainingStatusText.Text =
                $"Dataset preparation completed. {result.UnreviewedCount} recording(s) are not marked approved; listen and check transcripts before longer training.";
            if (result.UnreviewedCount > 0)
            {
                MessageBox.Show(
                    this,
                    $"Prepared {result.TotalCount} samples. {result.UnreviewedCount} recording(s) are not marked approved in the manifest.\n\n" +
                    "This is acceptable for an initial experiment, but inspect the transcripts and audio before using the adapter as a finished voice.",
                    "Dataset prepared — review recommended",
                    MessageBoxButton.OK,
                    MessageBoxImage.Information);
            }
        }
        catch (Exception ex)
        {
            VoiceTrainingStatusText.Text = "Local dataset preparation failed. Original recordings were not modified or uploaded. " + ex.Message;
            AppendVoiceTrainingLog(ex.ToString());
            MessageBox.Show(
                this,
                "The local MOSS audio-code dataset could not be prepared.\n\n" + ex.Message +
                "\n\nOriginal WAV files were not modified or uploaded. Completed audio-code entries may be resumed.",
                "Dataset preparation failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            VoiceTrainingProgress.IsIndeterminate = false;
            VoiceTrainingProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void CheckVoiceTrainingPreflight_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || !_voiceTraining.IsRuntimePrepared) return;

        _voiceTrainingBusy = true;
        VoiceTrainingProgress.Visibility = Visibility.Visible;
        VoiceTrainingProgress.IsIndeterminate = true;
        VoiceTrainingStatusText.Text = "Checking available RAM and CPU BF16 forward/backward support...";
        UpdateVoiceTrainingAvailability();
        try
        {
            await _voiceTraining.RunPreflightAsync(AppendVoiceTrainingLog);
            VoiceTrainingStatusText.Text = "CPU/RAM preflight passed. A small training smoke test can be attempted.";
        }
        catch (Exception ex)
        {
            VoiceTrainingStatusText.Text = "CPU/RAM preflight did not pass. No model training was started. " + ex.Message;
            AppendVoiceTrainingLog(ex.Message);
            MessageBox.Show(this, ex.Message, "Training preflight did not pass",
                MessageBoxButton.OK, MessageBoxImage.Information);
        }
        finally
        {
            _voiceTrainingBusy = false;
            VoiceTrainingProgress.IsIndeterminate = false;
            VoiceTrainingProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private async void RunVoiceTraining_Click(object sender, RoutedEventArgs e)
    {
        if (_voiceTrainingBusy || !_voiceTraining.IsRuntimePrepared || !_voiceTraining.IsDatasetPrepared)
            return;

        if (!int.TryParse(VoiceTrainingMaximumStepsBox.Text.Trim(), out var maximumSteps) ||
            maximumSteps < 1 || maximumSteps > 100000)
        {
            MessageBox.Show(this, "Enter a total training step target between 1 and 100000.",
                "Invalid training step target", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        _voiceTrainingBusy = true;
        VoiceTrainingLogText.Clear();
        VoiceTrainingProgress.Visibility = Visibility.Visible;
        VoiceTrainingProgress.IsIndeterminate = true;
        VoiceTrainingStatusText.Text = $"Checking CPU/RAM, then training or resuming the adapter up to {maximumSteps} total steps...";
        UpdateVoiceTrainingAvailability();

        try
        {
            await _voiceTraining.RunPreflightAsync(AppendVoiceTrainingLog);
            var trainingTask = _voiceTraining.RunTrainingAsync(maximumSteps, AppendVoiceTrainingLog);
            UpdateVoiceTrainingAvailability();
            await trainingTask;
            VoiceTrainingStatusText.Text =
                $"Training process finished. The latest adapter and optimizer checkpoint are stored locally under:\n{_voiceTraining.RunDirectory}\n" +
                "To continue, increase the total step target and run again.";
        }
        catch (Exception ex)
        {
            VoiceTrainingStatusText.Text =
                "Training did not complete. Any earlier complete checkpoints remain available for resume. " + ex.Message;
            AppendVoiceTrainingLog(ex.ToString());
            MessageBox.Show(
                this,
                "MOSS v1.5 adapter training did not complete.\n\n" + ex.Message +
                "\n\nAny previously completed checkpoints remain local and can be resumed. The base model and original WAV files were not modified.",
                "Voice training stopped",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            _voiceTrainingBusy = false;
            VoiceTrainingProgress.IsIndeterminate = false;
            VoiceTrainingProgress.Visibility = Visibility.Collapsed;
            UpdateVoiceTrainingAvailability();
        }
    }

    private void StopVoiceTraining_Click(object sender, RoutedEventArgs e)
    {
        _voiceTraining.RequestStop(AppendVoiceTrainingLog);
        VoiceTrainingStatusText.Text = "Stop requested. The current training step will finish before the next checkpoint is saved.";
        UpdateVoiceTrainingAvailability();
    }

    private void OpenVoiceTrainingFolder_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            _voiceTraining.OpenTrainingFolder();
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, "Could not open the training-data folder.\n\n" + ex.Message,
                "Folder unavailable", MessageBoxButton.OK, MessageBoxImage.Information);
        }
    }
}
