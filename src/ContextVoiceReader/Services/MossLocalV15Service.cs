using System.Collections.Concurrent;
using System.IO;
using System.Net.Http;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;

namespace ContextVoiceReader.Services;

public sealed record MossV15BatchRequest(
    string PromptId,
    string Language,
    string ReferenceAudioPath,
    string Text,
    string OutputPath);

public sealed record MossV15BatchItemResult(
    string PromptId,
    string Language,
    string OutputPath,
    bool Success,
    string Message);

public sealed record MossV15BatchRunResult(
    IReadOnlyList<MossV15BatchItemResult> Items,
    TimeSpan Elapsed,
    int ServerPort);

public sealed class MossLocalV15Service
{
    private readonly string _localAppData =
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase
    };

    public string RuntimeRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "ModelRuntime", "OpenMOSS-Local-v1.5");

    public string EngineDirectory => Path.Combine(RuntimeRoot, "engine");
    public string ServerExecutable => Path.Combine(EngineDirectory, "moss-tts-server.exe");
    public string ModelDirectory => Path.Combine(RuntimeRoot, "models");
    public string ModelPath => Path.Combine(ModelDirectory, "moss-tts-local-1.5-q8_0.gguf");
    public string ExtrasPath => Path.Combine(ModelDirectory, "moss-tts-local-1.5-q8_0.extras.gguf");
    public string InstallMarkerPath => Path.Combine(RuntimeRoot, "openmoss-local-v15-install.json");

    public bool IsPrepared =>
        File.Exists(ServerExecutable) &&
        File.Exists(InstallMarkerPath) &&
        File.Exists(ModelPath) &&
        new FileInfo(ModelPath).Length >= 4_500_000_000L &&
        File.Exists(ExtrasPath) &&
        new FileInfo(ExtrasPath).Length >= 4_300_000_000L;

    public string GetStatusText() => IsPrepared
        ? "MOSS-TTS-Local-Transformer v1.5 is installed (Q8, local CPU runtime)."
        : "MOSS v1.5 is not prepared. One-time setup downloads the Windows runtime and approximately 9.1 GB of public model files.";

    public async Task PrepareAsync(Action<string>? reportLine = null)
    {
        var setupScript = Path.Combine(AppContext.BaseDirectory, "tools", "Setup-OpenMossLocalV15.ps1");
        if (!File.Exists(setupScript))
            throw new FileNotFoundException("The OpenMOSS v1.5 setup script was not found beside the application.", setupScript);

        Directory.CreateDirectory(RuntimeRoot);
        var startInfo = CreateProcessStartInfo("powershell.exe");
        startInfo.WorkingDirectory = AppContext.BaseDirectory;
        startInfo.ArgumentList.Add("-NoProfile");
        startInfo.ArgumentList.Add("-ExecutionPolicy");
        startInfo.ArgumentList.Add("Bypass");
        startInfo.ArgumentList.Add("-File");
        startInfo.ArgumentList.Add(setupScript);
        startInfo.ArgumentList.Add("-InstallRoot");
        startInfo.ArgumentList.Add(RuntimeRoot);

        var result = await RunProcessAsync(startInfo, reportLine);
        if (result.ExitCode != 0)
            throw new InvalidOperationException("OpenMOSS v1.5 setup failed. " + FormatProcessErrors(result.Errors));

        if (!IsPrepared)
            throw new InvalidOperationException("Setup ended, but the verified OpenMOSS runtime or model files are missing.");
    }

    public async Task<MossV15BatchRunResult> GenerateBatchAsync(
        IReadOnlyCollection<MossV15BatchRequest> requests,
        Action<string>? reportLine = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsPrepared)
            throw new InvalidOperationException("Prepare MOSS-TTS-Local-Transformer v1.5 first.");

        if (requests.Count == 0)
            throw new ArgumentException("The synthesis batch is empty.", nameof(requests));

        foreach (var request in requests)
        {
            if (request.Language is not ("en" or "hu"))
                throw new ArgumentException($"Unsupported language for {request.PromptId}: {request.Language}");
            if (!File.Exists(request.ReferenceAudioPath))
                throw new FileNotFoundException($"Reference WAV for {request.PromptId} was not found.", request.ReferenceAudioPath);
            if (string.IsNullOrWhiteSpace(request.Text))
                throw new ArgumentException($"Prompt text for {request.PromptId} is empty.");
        }

        var port = ReserveLoopbackPort();
        var server = StartServer(port, reportLine, out var serverOutputTask, out var serverErrorTask);
        using var http = new HttpClient
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}/"),
            Timeout = TimeSpan.FromMinutes(12)
        };

        var stopwatch = Stopwatch.StartNew();
        var results = new List<MossV15BatchItemResult>(requests.Count);
        try
        {
            await WaitForServerAsync(server, http, reportLine, cancellationToken);

            var index = 0;
            foreach (var request in requests)
            {
                cancellationToken.ThrowIfCancellationRequested();
                index++;
                reportLine?.Invoke($"[{index}/{requests.Count}] Generating {request.Language.ToUpperInvariant()} {request.PromptId}...");

                try
                {
                    var referenceBytes = await File.ReadAllBytesAsync(request.ReferenceAudioPath, cancellationToken);
                    if (referenceBytes.Length > 40 * 1024 * 1024)
                        throw new InvalidOperationException("Reference WAV exceeds the local server's 40 MB safety limit.");

                    var payload = new
                    {
                        text = request.Text,
                        language = request.Language,
                        reference_wav_b64 = Convert.ToBase64String(referenceBytes),
                        max_new_tokens = 4096,
                        response_format = "wav",
                        sampling = new { seed = 0 }
                    };

                    using var response = await http.PostAsJsonAsync("tts", payload, JsonOptions, cancellationToken);
                    if (!response.IsSuccessStatusCode)
                    {
                        var errorText = await response.Content.ReadAsStringAsync(cancellationToken);
                        throw new InvalidOperationException(
                            $"OpenMOSS returned HTTP {(int)response.StatusCode}: {Limit(errorText, 700)}");
                    }

                    var audioBytes = await response.Content.ReadAsByteArrayAsync(cancellationToken);
                    if (audioBytes.Length <= 44 ||
                        audioBytes[0] != (byte)'R' ||
                        audioBytes[1] != (byte)'I' ||
                        audioBytes[2] != (byte)'F' ||
                        audioBytes[3] != (byte)'F')
                        throw new InvalidOperationException("The local TTS server returned an invalid or empty WAV.");

                    var fullOutput = Path.GetFullPath(request.OutputPath);
                    Directory.CreateDirectory(Path.GetDirectoryName(fullOutput)!);
                    await File.WriteAllBytesAsync(fullOutput, audioBytes, cancellationToken);

                    results.Add(new MossV15BatchItemResult(
                        request.PromptId, request.Language, fullOutput, true,
                        $"{audioBytes.Length:N0} bytes written."));
                    reportLine?.Invoke($"[{index}/{requests.Count}] DONE {request.PromptId}");
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    results.Add(new MossV15BatchItemResult(
                        request.PromptId, request.Language, request.OutputPath, false, ex.Message));
                    reportLine?.Invoke($"[{index}/{requests.Count}] FAILED {request.PromptId}: {ex.Message}");
                }
            }

            return new MossV15BatchRunResult(results, stopwatch.Elapsed, port);
        }
        finally
        {
            StopServer(server, reportLine);
            try
            {
                await Task.WhenAll(serverOutputTask, serverErrorTask);
            }
            catch (Exception ex)
            {
                reportLine?.Invoke("OpenMOSS server log stream ended with: " + ex.Message);
            }
            server.Dispose();
        }
    }

    private Process StartServer(int port, Action<string>? reportLine, out Task outputPump, out Task errorPump)
    {
        var startInfo = CreateProcessStartInfo(ServerExecutable);
        startInfo.WorkingDirectory = EngineDirectory;
        startInfo.ArgumentList.Add("--model");
        startInfo.ArgumentList.Add(ModelPath);
        startInfo.ArgumentList.Add("--host");
        startInfo.ArgumentList.Add("127.0.0.1");
        startInfo.ArgumentList.Add("--port");
        startInfo.ArgumentList.Add(port.ToString(System.Globalization.CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add("--n-gpu-layers");
        startInfo.ArgumentList.Add("0");
        startInfo.ArgumentList.Add("--aux-cpu");

        // The API is explicitly bound to loopback. CPU execution is forced by
        // --n-gpu-layers 0 and --aux-cpu; no remote service is contacted.

        var process = new Process { StartInfo = startInfo, EnableRaisingEvents = true };
        if (!process.Start())
            throw new InvalidOperationException("Could not start the local OpenMOSS server.");

        outputPump = PumpLinesAsync(process.StandardOutput, reportLine, null);
        errorPump = PumpLinesAsync(process.StandardError, reportLine, null);
        return process;
    }

    private static async Task WaitForServerAsync(
        Process server,
        HttpClient http,
        Action<string>? reportLine,
        CancellationToken cancellationToken)
    {
        var deadline = DateTime.UtcNow.AddMinutes(8);
        Exception? lastError = null;
        reportLine?.Invoke("Starting the local CPU inference server and loading the v1.5 model...");

        while (DateTime.UtcNow < deadline)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (server.HasExited)
                throw new InvalidOperationException(
                    $"The local OpenMOSS server exited during startup (code {server.ExitCode}).");

            try
            {
                using var response = await http.GetAsync("health", cancellationToken);
                if (response.IsSuccessStatusCode)
                {
                    reportLine?.Invoke("OpenMOSS server is ready on 127.0.0.1. Model loaded.");
                    return;
                }
                lastError = new InvalidOperationException($"Health endpoint returned HTTP {(int)response.StatusCode}.");
            }
            catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException)
            {
                lastError = ex;
            }

            await Task.Delay(750, cancellationToken);
        }

        throw new TimeoutException("Timed out while loading the local OpenMOSS model. " +
            (lastError?.Message ?? "The health endpoint did not become ready."));
    }

    private static void StopServer(Process process, Action<string>? reportLine)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
                process.WaitForExit(10_000);
            }
        }
        catch (Exception ex)
        {
            reportLine?.Invoke("Could not stop the local inference server cleanly: " + ex.Message);
        }
        finally
        {
            // The caller awaits the redirected output pumps before disposing the process.
        }
    }

    private static int ReserveLoopbackPort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private static ProcessStartInfo CreateProcessStartInfo(string executable)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = executable,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        startInfo.Environment["TOKENIZERS_PARALLELISM"] = "false";
        return startInfo;
    }

    private static async Task<(int ExitCode, List<string> Errors)> RunProcessAsync(
        ProcessStartInfo startInfo,
        Action<string>? reportLine)
    {
        using var process = new Process { StartInfo = startInfo };
        var errors = new ConcurrentQueue<string>();
        if (!process.Start())
            throw new InvalidOperationException($"Could not start process: {startInfo.FileName}");

        var stdoutTask = PumpLinesAsync(process.StandardOutput, reportLine, null);
        var stderrTask = PumpLinesAsync(process.StandardError, reportLine, errors);
        await process.WaitForExitAsync();
        await Task.WhenAll(stdoutTask, stderrTask);
        return (process.ExitCode, errors.ToList());
    }

    private static async Task PumpLinesAsync(
        StreamReader reader,
        Action<string>? reportLine,
        ConcurrentQueue<string>? errors)
    {
        while (await reader.ReadLineAsync() is { } line)
        {
            if (errors is not null && !string.IsNullOrWhiteSpace(line))
                errors.Enqueue(line);
            if (!string.IsNullOrWhiteSpace(line))
                reportLine?.Invoke(line);
        }
    }

    private static string FormatProcessErrors(IReadOnlyList<string> errors) =>
        errors.Count == 0
            ? "See the setup log in the application for details."
            : string.Join(Environment.NewLine, errors.TakeLast(12));

    private static string Limit(string text, int maxLength) =>
        string.IsNullOrWhiteSpace(text) || text.Length <= maxLength
            ? text
            : text[..maxLength] + "…";
}
