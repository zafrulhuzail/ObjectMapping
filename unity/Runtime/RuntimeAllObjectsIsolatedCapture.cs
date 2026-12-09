// Attach beside RuntimeContextCapture. No target assignment is needed for batch capture.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

[RequireComponent(typeof(RuntimeIsolatedCapture))]
public class RuntimeAllObjectsIsolatedCapture : MonoBehaviour
{
    public bool captureOnStart = false;
    public bool IsRunning { get; private set; }
    public int completed;
    public int total;
    [Tooltip("Export destination. Leave empty for the default timestamped folder. Relative paths are inside persistentDataPath.")]
    public string outputFolder;
    bool stopRequested;

    [Serializable] public class Entry
    {
        public string object_name, object_id, folder, error;
        public bool success;
    }
    [Serializable] public class Report
    {
        public string scene, state;
        public List<Entry> objects = new List<Entry>();
    }

    void Start() { if (captureOnStart) CaptureAll(); }

    [ContextMenu("Capture ALL scene objects isolated (Play mode)")]
    public void CaptureAll()
    {
        if (!Application.isPlaying || IsRunning) return;
        StartCoroutine(Run());
    }

    [ContextMenu("Stop batch capture")]
    public void StopCapture() { stopRequested = true; }

    // Explicit MappingObject parents or LOD groups preserve multi-mesh objects.
    // Otherwise each renderer GameObject is a separate target.
    GameObject ObjectRoot(Renderer renderer)
    {
        for (Transform part = renderer.transform; part != null; part = part.parent)
            if (part.GetComponent("MappingObject") != null) return part.gameObject;
        LODGroup lod = renderer.GetComponentInParent<LODGroup>();
        return lod != null ? lod.gameObject : renderer.gameObject;
    }

    IEnumerator Run()
    {
        IsRunning = true;
        stopRequested = false;
        completed = 0;
        Scene scene = SceneManager.GetActiveScene();
        var objects = FindObjectsOfType<Renderer>().Where(r => r.gameObject.scene == scene
            && r.enabled && !r.forceRenderingOff && (r is MeshRenderer || r is SkinnedMeshRenderer))
            .Select(ObjectRoot).Distinct().OrderBy(obj => obj.GetInstanceID()).ToList();
        total = objects.Count;
        // Keep the Inspector setting unchanged throughout this batch.
        string exportFolder = outputFolder;
        if (string.IsNullOrWhiteSpace(exportFolder))
        {
            exportFolder = Path.Combine(Application.persistentDataPath, "isolated-captures",
                "all-objects-" + DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff"));
        }
        else
        {
            exportFolder = exportFolder.Trim();
            if (!Path.IsPathRooted(exportFolder))
                exportFolder = Path.Combine(Application.persistentDataPath, exportFolder);
        }
        try
        {
            exportFolder = Path.GetFullPath(exportFolder);
            Directory.CreateDirectory(exportFolder);
        }
        catch (Exception error)
        {
            IsRunning = false;
            Debug.LogError("Cannot create capture output folder: " + exportFolder + "\n" + error.Message);
            yield break;
        }
        var report = new Report { scene = scene.name, state = "running" };
        RuntimeIsolatedCapture capture = GetComponent<RuntimeIsolatedCapture>();
        try
        {
            foreach (GameObject obj in objects)
            {
                if (stopRequested || SceneManager.GetActiveScene() != scene) break;
                var entry = new Entry { object_name = obj != null ? obj.name : "Deleted object",
                    object_id = obj != null ? obj.GetInstanceID().ToString() : "",
                    folder = "object-" + completed.ToString("D5") };
                try
                {
                    if (obj == null) throw new InvalidOperationException("Object was deleted.");
                    capture.CaptureIsolated(obj, Path.Combine(exportFolder, entry.folder));
                    entry.success = true;
                }
                catch (Exception error) { entry.error = error.Message; Debug.LogWarning(entry.object_name + ": " + error.Message); }
                report.objects.Add(entry);
                completed++;
                File.WriteAllText(Path.Combine(exportFolder, "batch-report.json"), JsonUtility.ToJson(report, true));
                // Give normal gameplay a frame before capturing the next target.
                yield return null;
            }
            report.state = completed != total ? "cancelled"
                : report.objects.Any(entry => !entry.success) ? "complete with failures" : "complete";
        }
        finally
        {
            IsRunning = false;
            if (report.state == "running") report.state = "interrupted";
            File.WriteAllText(Path.Combine(exportFolder, "batch-report.json"), JsonUtility.ToJson(report, true));
            Debug.Log("Runtime isolated batch " + report.state + ". Output: " + exportFolder);
        }
    }
}
