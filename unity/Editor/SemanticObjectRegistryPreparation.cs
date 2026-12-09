#if UNITY_EDITOR
using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class SemanticObjectRegistryPreparation
{
    [MenuItem("Object Mapping/Retrieval/Prepare runtime object ID registry")]
    public static void Prepare()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) throw new Exception("Stop Play mode first.");
        Scene scene = SceneManager.GetActiveScene();
        if (string.IsNullOrEmpty(scene.path) || scene.isDirty) throw new Exception("Save the scene first so IDs are stable.");
        SemanticObjectRegistry registry = null;
        foreach (var existing in UnityEngine.Object.FindObjectsOfType<SemanticObjectRegistry>(true))
            if (existing.gameObject.scene == scene) registry = existing;
        var entries = new System.Collections.Generic.List<SemanticObjectRegistry.Entry>();
        foreach (GameObject root in scene.GetRootGameObjects())
        foreach (Transform transform in root.GetComponentsInChildren<Transform>(true))
        {
            if (registry != null && transform.gameObject == registry.gameObject) continue;
            GlobalObjectId id = GlobalObjectId.GetGlobalObjectIdSlow(transform.gameObject);
            if (id.targetObjectId == 0) throw new Exception("An object has no saved stable ID. Save and retry.");
            entries.Add(new SemanticObjectRegistry.Entry { object_id = id.ToString(), target = transform.gameObject });
        }
        if (registry == null)
        {
            var manager = new GameObject("Semantic object ID registry");
            Undo.RegisterCreatedObjectUndo(manager, "Create semantic registry");
            registry = Undo.AddComponent<SemanticObjectRegistry>(manager);
        }
        Undo.RecordObject(registry, "Prepare stable object references");
        using (var sha = SHA256.Create())
            registry.scene_id = "scene_" + BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(scene.path))).Replace("-", "").ToLowerInvariant().Substring(0, 20);
        registry.objects = entries;
        EditorUtility.SetDirty(registry);
        EditorSceneManager.MarkSceneDirty(scene);
        Debug.Log("Stable ID registry prepared. Save this scene before building. Scene ID: " + registry.scene_id);
    }
}
#endif
