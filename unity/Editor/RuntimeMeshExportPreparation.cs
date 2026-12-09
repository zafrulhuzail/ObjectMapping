// Keep in Assets/Editor. Retains original mesh references before runtime static batching.
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;

[InitializeOnLoad]
public class RuntimeMeshExportPreparation : IProcessSceneWithReport
{
    public int callbackOrder { get { return 0; } }
    static RuntimeMeshExportPreparation()
    {
        EditorApplication.playModeStateChanged += OnPlayMode;
    }
    static void OnPlayMode(PlayModeStateChange state)
    {
        // Capture the original meshes before Play mode replaces them with batches.
        if (state != PlayModeStateChange.ExitingEditMode) return;
        for (int i = 0; i < SceneManager.sceneCount; i++) Prepare(SceneManager.GetSceneAt(i));
    }
    public void OnProcessScene(Scene scene, BuildReport report) { Prepare(scene); }
    static void Prepare(Scene scene)
    {
        if (!scene.isLoaded) return;
        foreach (GameObject root in scene.GetRootGameObjects())
        foreach (MeshFilter filter in root.GetComponentsInChildren<MeshFilter>(true))
        {
            Mesh mesh = filter.sharedMesh;
            MeshFilter source = PrefabUtility.GetCorrespondingObjectFromSource(filter);
            if (source != null && source.sharedMesh != null) mesh = source.sharedMesh;
            if (mesh == null || !mesh.isReadable) continue;
            RuntimeMeshExportSource reference = filter.GetComponent<RuntimeMeshExportSource>();
            if (reference == null) reference = filter.gameObject.AddComponent<RuntimeMeshExportSource>();
            reference.originalMesh = mesh;
        }
    }
}
