// Runtime evidence export. Attach to any GameObject. No UnityEditor dependency.
using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.Rendering;

public class RuntimeUVTextureExport : MonoBehaviour
{
    [Serializable] public class Part { public int material_index; public string topology; public int[] indices; }
    [Serializable] public class Property { public string name, type; public float number; public Color color; public Vector4 vector; public string texture_file; public Vector2 scale, offset; }
    [Serializable] public class MaterialInfo { public string name, shader; public List<Property> properties = new List<Property>(); }
    [Serializable] public class MeshInfo
    {
        public string object_name, hierarchy_path, runtime_object_id, mesh_name;
        public bool mesh_readable;
        public Vector3 position; public Quaternion rotation; public Vector3 scale;
        public Matrix4x4 local_to_world;
        public Vector3[] vertices; public Vector2[] uv0;
        public List<Part> submeshes = new List<Part>();
        public List<MaterialInfo> materials = new List<MaterialInfo>();
        public List<string> warnings = new List<string>();
    }
    [Serializable] public class Entry { public string object_name, runtime_object_id, file; }
    [Serializable] public class Manifest { public string scene; public List<Entry> objects = new List<Entry>(); public string notes = "Runtime IDs are session-specific. Statically batched renderers use the original mesh reference when supplied by RuntimeMeshExportPreparation. Meshes require Read/Write Enabled for vertex and UV access. Skinned meshes use the shared bind-pose mesh, not baked animation. Texture PNGs are GPU-decoded pixels, not original source-file bytes or a final shaded appearance. UV coordinates and material texture scale/offset are exported for later cropping. No UV crop is performed here."; }
    [Tooltip("Export destination. Leave empty for the default timestamped folder. Relative paths are inside persistentDataPath.")]
    public string outputFolder;

    [ContextMenu("Export scene UVs and textures (Play mode)")]
    public void ExportScene()
    {
        if (!Application.isPlaying) { Debug.LogWarning("Enter Play mode before runtime export."); return; }
        Scene scene = SceneManager.GetActiveScene();
        // Keep the Inspector value unchanged. Use a separate path for this export.
        string exportFolder = outputFolder;
        if (string.IsNullOrWhiteSpace(exportFolder))
        {
            exportFolder = Path.Combine(Application.persistentDataPath, "uv-texture-exports", DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff"));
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
            Directory.CreateDirectory(Path.Combine(exportFolder, "textures"));
        }
        catch (Exception error)
        {
            Debug.LogError("Cannot create runtime export folder: " + exportFolder + "\n" + error.Message);
            return;
        }
        var manifest = new Manifest { scene = scene.path };
        var textureFiles = new Dictionary<int, string>();
        foreach (GameObject root in scene.GetRootGameObjects())
        foreach (Renderer renderer in root.GetComponentsInChildren<Renderer>(true))
        {
            Mesh mesh = null;
            if (renderer is SkinnedMeshRenderer) mesh = ((SkinnedMeshRenderer)renderer).sharedMesh;
            else { MeshFilter filter = renderer.GetComponent<MeshFilter>(); if (filter != null) mesh = filter.sharedMesh; }
            RuntimeMeshExportSource original = renderer.GetComponent<RuntimeMeshExportSource>();
            if (renderer.isPartOfStaticBatch && original != null && original.originalMesh != null)
                mesh = original.originalMesh;
            if (mesh == null) continue;
            var record = new MeshInfo { object_name = renderer.name, hierarchy_path = Hierarchy(renderer.transform), runtime_object_id = renderer.gameObject.GetInstanceID().ToString(), mesh_name = mesh.name, mesh_readable = mesh.isReadable, position = renderer.transform.position, rotation = renderer.transform.rotation, scale = renderer.transform.lossyScale, local_to_world = renderer.localToWorldMatrix };
            try
            {
                if (mesh.isReadable)
                {
                    record.vertices = mesh.vertices; record.uv0 = mesh.uv;
                    for (int i = 0; i < mesh.subMeshCount; i++) record.submeshes.Add(new Part { material_index = i, topology = mesh.GetTopology(i).ToString(), indices = mesh.GetIndices(i) });
                    if (record.uv0.Length == 0) record.warnings.Add("Mesh has no UV0 coordinates.");
                }
                else record.warnings.Add("Mesh is not CPU-readable. Enable Read/Write on the mesh import settings before building to export UVs and vertices.");
                foreach (Material material in renderer.sharedMaterials)
                {
                    var info = new MaterialInfo(); record.materials.Add(info);
                    if (material == null) { record.warnings.Add("Missing material slot."); continue; }
                    info.name = material.name; info.shader = material.shader.name;
                    for (int i = 0; i < material.shader.GetPropertyCount(); i++)
                    {
                        string name = material.shader.GetPropertyName(i);
                        ShaderPropertyType type = material.shader.GetPropertyType(i);
                        var property = new Property { name = name, type = type.ToString() }; info.properties.Add(property);
                        if (type == ShaderPropertyType.Color) property.color = material.GetColor(name);
                        else if (type == ShaderPropertyType.Vector) property.vector = material.GetVector(name);
                        else if (type == ShaderPropertyType.Float || type == ShaderPropertyType.Range) property.number = material.GetFloat(name);
                        else if (type == ShaderPropertyType.Int) property.number = material.GetInteger(name);
                        else if (type == ShaderPropertyType.Texture)
                        {
                            property.scale = material.GetTextureScale(name); property.offset = material.GetTextureOffset(name);
                            Texture texture = material.GetTexture(name);
                            if (texture == null) continue;
                            if (texture.dimension != TextureDimension.Tex2D) { record.warnings.Add(name + ": only 2D textures can be exported as PNG."); continue; }
                            try
                            {
                                string file;
                                if (!textureFiles.TryGetValue(texture.GetInstanceID(), out file))
                                {
                                    file = "textures/texture-" + textureFiles.Count.ToString("D5") + ".png";
                                    SaveTexture(texture, Path.Combine(exportFolder, file)); textureFiles.Add(texture.GetInstanceID(), file);
                                }
                                property.texture_file = file;
                            }
                            catch (Exception error) { record.warnings.Add(name + ": " + error.Message); }
                        }
                    }
                }
                if (renderer.HasPropertyBlock()) record.warnings.Add("Renderer MaterialPropertyBlock overrides are not exported.");
            }
            catch (Exception error) { record.warnings.Add(error.ToString()); }
            string filename = "object-" + manifest.objects.Count.ToString("D5") + "-uv-materials.json";
            File.WriteAllText(Path.Combine(exportFolder, filename), JsonUtility.ToJson(record, true));
            manifest.objects.Add(new Entry { object_name = record.object_name, runtime_object_id = record.runtime_object_id, file = filename });
        }
        File.WriteAllText(Path.Combine(exportFolder, "manifest.json"), JsonUtility.ToJson(manifest, true));
        Debug.Log("Runtime UV and texture export saved: " + exportFolder);
    }

    static string Hierarchy(Transform obj) { return obj.parent == null ? obj.name : Hierarchy(obj.parent) + "/" + obj.name; }
    static void SaveTexture(Texture texture, string path)
    {
        RenderTexture previous = RenderTexture.active;
        RenderTexture temporary = RenderTexture.GetTemporary(texture.width, texture.height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        Texture2D image = null;
        try
        {
            Graphics.Blit(texture, temporary); RenderTexture.active = temporary;
            image = new Texture2D(texture.width, texture.height, TextureFormat.RGBA32, false);
            image.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0); image.Apply();
            File.WriteAllBytes(path, image.EncodeToPNG());
        }
        finally { RenderTexture.active = previous; RenderTexture.ReleaseTemporary(temporary); if (image != null) Destroy(image); }
    }
}
