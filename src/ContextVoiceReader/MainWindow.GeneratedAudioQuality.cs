using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows;

using ContextVoiceReader.Models;
using ContextVoiceReader.Services;

namespace ContextVoiceReader;

public partial class MainWindow
{
    private readonly ObservableCollection<GeneratedAudioQualityItem> _generatedQualityItems = [];
    private readonly GeneratedAudioQualityService _generatedAudioQuality = new();

    private void InitializeGeneratedAudioQuality()
    {
        GeneratedAudioQualityGrid.ItemsSource = _generatedQualityItems;
    }

    private async void AnalyzeGeneratedAudio_Click(object sender, RoutedEventArgs e)
    {
        AnalyzeGeneratedAudioButton.IsEnabled = false;
        OpenSelectedGeneratedAudioButton.IsEnabled = false;
        OpenSelectedReferenceAudioButton.IsEnabled = false;
        GeneratedAudioQualityStatusText.Text = "Scanning generated WAV files locally…";
        GeneratedAudioQualityGrid.ItemsSource = null;
        _generatedQualityItems.Clear();
        ClearOfflineSpeechRecognitionResults();

        try
        {
            var items = await _generatedAudioQuality.AnalyzeDirectoryAsync(_localModel.OutputDirectory);
            foreach (var item in items)
                _generatedQualityItems.Add(item);

            var passed = items.Count(x => x.Status == "PASS");
            var review = items.Count(x => x.Status == "REVIEW");
            var failed = items.Count(x => x.Status == "FAIL");

            if (items.Count == 0)
            {
                GeneratedAudioQualityStatusText.Text =
                    $"No generated WAV files were found under {_localModel.OutputDirectory}";
                QualityReportPathText.Text = "";
                return;
            }

            var reportDirectory = Path.Combine(_localModel.OutputDirectory, "QualityReports");
            Directory.CreateDirectory(reportDirectory);
            var reportPath = Path.Combine(reportDirectory,
                $"GeneratedAudioQA-{DateTime.Now:yyyyMMdd-HHmmss}.csv");
            await File.WriteAllTextAsync(reportPath,
                GeneratedAudioQualityService.BuildCsv(items), new UTF8Encoding(true));

            GeneratedAudioQualityStatusText.Text =
                $"Checked {items.Count} WAV files: {passed} PASS, {review} REVIEW, {failed} FAIL. " +
                "PASS means basic signal checks only. Use offline transcript comparison for word recognition; listen for naturalness and voice similarity.";
            QualityReportPathText.Text = "Local CSV report: " + reportPath;
        }
        catch (Exception ex)
        {
            GeneratedAudioQualityStatusText.Text = "Audio quality scan failed: " + ex.Message;
            QualityReportPathText.Text = "";
            MessageBox.Show(this, ex.Message, "Generated audio QA failed",
                MessageBoxButton.OK, MessageBoxImage.Warning);
        }
        finally
        {
            GeneratedAudioQualityGrid.ItemsSource = _generatedQualityItems;

            if (GeneratedAudioQualityGrid.SelectedItem is not GeneratedAudioQualityItem)
            {
                GeneratedAudioQualityGrid.SelectedItem = _generatedQualityItems.FirstOrDefault(item =>
                    File.Exists(item.FullPath) && File.Exists(item.ReferenceAudioPath))
                    ?? _generatedQualityItems.FirstOrDefault();
            }

            UpdateAudioComparisonSelection();
            AnalyzeGeneratedAudioButton.IsEnabled = true;

            var selected = GeneratedAudioQualityGrid.SelectedItem as GeneratedAudioQualityItem;
            OpenSelectedGeneratedAudioButton.IsEnabled =
                selected is not null && File.Exists(selected.FullPath);
            OpenSelectedReferenceAudioButton.IsEnabled =
                selected is not null && File.Exists(selected.ReferenceAudioPath);
            UpdateSpeechRecognitionAvailability();
        }
    }

    private void OpenSelectedGeneratedAudio_Click(object sender, RoutedEventArgs e)
    {
        if (GeneratedAudioQualityGrid.SelectedItem is not GeneratedAudioQualityItem item ||
            !File.Exists(item.FullPath))
        {
            MessageBox.Show(this, "Select a generated WAV file first.",
                "No audio selected", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        Process.Start(new ProcessStartInfo(item.FullPath) { UseShellExecute = true });
    }

    private void OpenSelectedReferenceAudio_Click(object sender, RoutedEventArgs e)
    {
        if (GeneratedAudioQualityGrid.SelectedItem is not GeneratedAudioQualityItem item ||
            string.IsNullOrWhiteSpace(item.ReferenceAudioPath) ||
            !File.Exists(item.ReferenceAudioPath))
        {
            MessageBox.Show(this, "This row has no matching source recording in the local dataset index.",
                "Reference WAV not found", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        Process.Start(new ProcessStartInfo(item.ReferenceAudioPath) { UseShellExecute = true });
    }

    private void OpenQualityReportFolder_Click(object sender, RoutedEventArgs e)
    {
        var folder = Path.Combine(_localModel.OutputDirectory, "QualityReports");
        if (!Directory.Exists(folder))
        {
            MessageBox.Show(this, "Run the generated-audio scan first to create a report folder.",
                "No report yet", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        Process.Start(new ProcessStartInfo("explorer.exe", folder) { UseShellExecute = true });
    }
}
