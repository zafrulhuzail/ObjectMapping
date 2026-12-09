// Runtime isolated capture reuses the context camera and angle scoring.
using System;
using System.IO;
using UnityEngine;

[RequireComponent(typeof(RuntimeContextCapture))]
public class RuntimeIsolatedCapture : MonoBehaviour
{
    public GameObject target;
    public int imageSize = 1024;
    [Range(1, 36)] public int viewAngleCount = 8;
    [Range(1, 36)] public int viewsToSave = 5;

    public string CaptureIsolated(GameObject current, string outputFolder = null)
    {
        if (!Application.isPlaying) throw new InvalidOperationException("Use runtime isolated capture in Play mode.");
        RuntimeContextCapture capture = GetComponent<RuntimeContextCapture>();
        string folder = outputFolder ?? Path.Combine(Application.persistentDataPath, "isolated-captures",
            DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff"));
        int previousSize = capture.imageSize;
        int previousAngles = capture.viewAngleCount;
        int previousViews = capture.contextViewsToSave;
        bool previousFloor = capture.includeSupportingFloor;
        bool previousContact = capture.requireTouchingNeighbours;
        try
        {
            capture.imageSize = imageSize;
            capture.viewAngleCount = viewAngleCount;
            capture.contextViewsToSave = viewsToSave;
            capture.includeSupportingFloor = false;
            capture.requireTouchingNeighbours = false;
            // No neighbours. The target is the only visible mesh group.
            capture.CaptureNeighbours(current, new GameObject[0], folder);
            string metadataPath = Path.Combine(folder, "context-metadata.json");
            string metadata = File.ReadAllText(metadataPath);
            for (int view = 0; view < Mathf.Clamp(viewsToSave, 1, 36); view++)
            {
                string oldName = "context-view-" + view + ".png";
                string newName = "isolated-view-" + view + ".png";
                MoveOutput(Path.Combine(folder, oldName), Path.Combine(folder, newName));
                metadata = metadata.Replace(oldName, newName);
            }
            MoveOutput(Path.Combine(folder, "context.png"), Path.Combine(folder, "isolated.png"));
            // Keep the saved metadata paths consistent with the renamed images.
            metadata = metadata.Replace("context_views", "isolated_views")
                .Replace("Nearby floors remain visible", "No floor is included");
            File.WriteAllText(Path.Combine(folder, "isolated-metadata.json"), metadata);
            File.Delete(metadataPath);
            string path = Path.Combine(folder, "isolated.png");
            Debug.Log("Runtime isolated capture saved: " + path);
            return path;
        }
        finally
        {
            capture.imageSize = previousSize;
            capture.viewAngleCount = previousAngles;
            capture.contextViewsToSave = previousViews;
            capture.includeSupportingFloor = previousFloor;
            capture.requireTouchingNeighbours = previousContact;
        }
    }

    static void MoveOutput(string source, string destination)
    {
        if (File.Exists(destination)) File.Delete(destination);
        File.Move(source, destination);
    }

    [ContextMenu("Capture assigned object isolated (Play mode)")]
    public void CaptureAssignedObject() { CaptureIsolated(target); }
}
