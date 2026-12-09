// Attach beside RuntimeContextCapture. No target assignment is needed for batch capture.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;

[RequireComponent(typeof(RuntimeContextCapture))]
public class RuntimeAllObjectsContextCapture : MonoBehaviour
{
    public float neighbourRadius = 2.5f;
    [Range(0, 20)]
    [Tooltip("Maximum neighbours per target. In touching mode, only contact-connected neighbours are selected. May use fewer; zero contacts are reported as a skipped capture.")]
    public int neighbourCount = 2;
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

    [ContextMenu("Capture ALL scene objects (Play mode)")]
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

    Bounds ObjectBounds(GameObject obj)
    {
        Renderer[] meshes = obj.GetComponentsInChildren<Renderer>().Where(r => r.enabled && !r.forceRenderingOff
            && (r is MeshRenderer || r is SkinnedMeshRenderer)).ToArray();
        if (meshes.Length == 0) throw new InvalidOperationException("No active mesh on " + obj.name);
        Bounds bounds = meshes[0].bounds;
        foreach (Renderer renderer in meshes) bounds.Encapsulate(renderer.bounds);
        return bounds;
    }

    bool CanBeNeighbour(GameObject candidate, GameObject target)
    {
        if (candidate == target || candidate.transform.IsChildOf(target.transform)
            || target.transform.IsChildOf(candidate.transform)) return false;
        string name = candidate.name.ToLowerInvariant();
        return !name.Contains("wall") && !name.Contains("floor") && !name.Contains("ceiling")
            && !name.Contains("window") && name != "ground";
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
            exportFolder = Path.Combine(Application.persistentDataPath, "context-captures",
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
        RuntimeContextCapture capture = GetComponent<RuntimeContextCapture>();
        capture.PrepareCamera();
        // A fresh cache per batch. Do not retain it across scene changes.
        var contactCache = new RuntimeContactNeighbours.Cache();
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
                    contactCache.Clear();
                    Bounds bounds = ObjectBounds(obj);
                    GameObject[] neighbours;
                    if (capture.requireTouchingNeighbours)
                    {
                        if (capture.contactTolerance < 0 || neighbourRadius <= 0)
                            throw new ArgumentException("Use a non-negative contact tolerance and a positive neighbour radius.");
                        // Walls/floors/ceilings can be necessary supports. No name filter in this mode.
                        neighbours = contactCache.Select(obj, objects.Where(other => other != null && other != obj),
                            Mathf.Clamp(neighbourCount, 0, 20), neighbourRadius, capture.contactTolerance).ToArray();
                    }
                    else neighbours = objects.Where(other => other != null && CanBeNeighbour(other, obj))
                        .Select(other => new { obj = other, distance = Vector3.Distance(ObjectBounds(other).center, bounds.center) })
                        .Where(other => other.distance <= neighbourRadius).OrderBy(other => other.distance).Take(Mathf.Clamp(neighbourCount, 0, 20)).Select(other => other.obj).ToArray();
                    if (neighbours.Length < neighbourCount)
                        Debug.LogWarning(obj.name + ": found " + neighbours.Length + " of " + neighbourCount
                            + " requested neighbours. In touching mode disconnected objects are never used as filler.");
                    capture.CaptureNeighbours(obj, neighbours, Path.Combine(exportFolder, entry.folder));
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
            Debug.Log("Runtime batch " + report.state + ". Output: " + exportFolder);
            foreach (string warning in contactCache.warnings.Distinct().Take(10)) Debug.LogWarning("Contact check: " + warning);
        }
    }
}
