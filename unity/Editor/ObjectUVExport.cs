// Put this script in Assets/Editor in any Unity project.
// Select an object, then choose Object Mapping > Export Selected Objects UVs.
using System;
using System.Collections.Generic;
using System.IO;
using Unity.Collections;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

public static class ObjectUVExport
{
    [Serializable] public class MeshExport
    {
        public string name, globalObjectID, hierarchyPath, mesh, meshAssetPath;
        public string note = "uv contains UV0 XY for the texture extractor. uvChannels preserves every available channel. Skinned meshes use their shared mesh UVs. Custom shader UV changes are not reproduced.";
        // Local-space positions and transform reconstruct the mesh in world space.
        public Vector3[] vertices;
        public Matrix4x4 localToWorldMatrix;
        public string geometryState;
        public Vector2[] uv;
        public List<UVChannel> uvChannels = new List<UVChannel>();
        public List<SubmeshExport> submeshes = new List<SubmeshExport>();
        public List<string> warnings = new List<string>();
    }
    [Serializable] public class UVChannel
    {
        public int channel, dimensions;
        public Vector4[] coordinates;
    }
    [Serializable] public class SubmeshExport
    {
        public int materialIndex;
        public string topology, material, shader, textureProperty, texturePath;
        public string baseTextureSelection;
        public int[] triangles;
        public Vector2 textureScale = Vector2.one;
        public Vector2 textureOffset;
        public List<TextureReference> textures = new List<TextureReference>();
    }
    [Serializable] public class TextureReference
    {
        public string property, path, type, wrapU, wrapV;
        public Vector2 scale, offset;
    }
    [Serializable] public class Manifest
    {
        public List<Entry> objects = new List<Entry>();
        public List<string> errors = new List<string>();
    }
    [Serializable] public class Entry
    {
        public string name, globalObjectID, file;
    }

    [MenuItem("Object Mapping/Export Selected Objects UVs")]
    public static void ExportSelected()
    {
        GameObject[] roots = Selection.gameObjects;
        if (roots.Length == 0)
        {
            Debug.LogWarning("Select an object in the Hierarchy first.");
            return;
        }
        ChooseFolder(roots);
    }

    [MenuItem("Object Mapping/Export Active Scene UVs")]
    public static void ExportScene()
    {
        ChooseFolder(SceneManager.GetActiveScene().GetRootGameObjects());
    }

    static void ChooseFolder(GameObject[] roots)
    {
        string folder = EditorUtility.OpenFolderPanel("Choose UV export folder", "", "");
        if (folder.Length == 0) return;
        // Each run has its own folder so previous exports are preserved.
        folder = Path.Combine(folder, "uv-export-" + DateTime.Now.ToString("yyyyMMdd-HHmmss-fff"));
        ExportRoots(roots, folder);
    }

    public static void ExportRoots(GameObject[] roots, string folder)
    {
        Directory.CreateDirectory(folder);
        Manifest manifest = new Manifest();
        HashSet<Renderer> visited = new HashSet<Renderer>();
        foreach (GameObject root in roots)
        {
            foreach (Renderer renderer in root.GetComponentsInChildren<Renderer>(true))
            {
                if (!visited.Add(renderer)) continue;
                Mesh mesh = null;
                MeshFilter filter = renderer.GetComponent<MeshFilter>();
                if (filter != null) mesh = filter.sharedMesh;
                if (renderer is SkinnedMeshRenderer skinned) mesh = skinned.sharedMesh;
                if (mesh == null) continue;
                try
                {
                    MeshExport data = ReadMesh(renderer, mesh);
                    string file = "object-" + manifest.objects.Count.ToString("D5") + "-uv.json";
                    File.WriteAllText(Path.Combine(folder, file), JsonUtility.ToJson(data, true));
                    manifest.objects.Add(new Entry { name = data.name, globalObjectID = data.globalObjectID, file = file });
                }
                catch (Exception error)
                {
                    manifest.errors.Add(renderer.name + ": " + error.Message);
                }
            }
        }
        File.WriteAllText(Path.Combine(folder, "manifest.json"), JsonUtility.ToJson(manifest, true));
        Debug.Log("UV_EXPORT_SAVED " + folder + " meshes=" + manifest.objects.Count + " errors=" + manifest.errors.Count);
    }

    static MeshExport ReadMesh(Renderer renderer, Mesh mesh)
    {
        MeshExport result = new MeshExport();
        result.name = renderer.name;
        result.globalObjectID = GlobalObjectId.GetGlobalObjectIdSlow(renderer.gameObject).ToString();
        result.hierarchyPath = renderer.name;
        for (Transform parent = renderer.transform.parent; parent != null; parent = parent.parent)
            result.hierarchyPath = parent.name + "/" + result.hierarchyPath;
        result.mesh = mesh.name;
        result.meshAssetPath = AssetDatabase.GetAssetPath(mesh);
        result.uv = new Vector2[0];
        result.localToWorldMatrix = renderer.localToWorldMatrix;
        result.geometryState = renderer is SkinnedMeshRenderer ? "shared mesh, not posed or deformed" : "static shared mesh";

        // This Editor API also reads meshes whose import Read/Write setting is off.
        // The using blocks release the temporary memory automatically.
        using (Mesh.MeshDataArray snapshot = MeshUtility.AcquireReadOnlyMeshData(mesh))
        {
            Mesh.MeshData data = snapshot[0];
            using (NativeArray<Vector3> positions = new NativeArray<Vector3>(data.vertexCount, Allocator.Temp))
            {
                data.GetVertices(positions);
                result.vertices = positions.ToArray();
            }
            for (int channel = 0; channel < 8; channel++)
            {
                VertexAttribute attribute = (VertexAttribute)((int)VertexAttribute.TexCoord0 + channel);
                if (!data.HasVertexAttribute(attribute)) continue;
                using (NativeArray<Vector4> coordinates = new NativeArray<Vector4>(data.vertexCount, Allocator.Temp))
                {
                    data.GetUVs(channel, coordinates);
                    result.uvChannels.Add(new UVChannel { channel = channel, dimensions = data.GetVertexAttributeDimension(attribute), coordinates = coordinates.ToArray() });
                    if (channel == 0)
                    {
                        result.uv = new Vector2[data.vertexCount];
                        for (int i = 0; i < data.vertexCount; i++)
                            result.uv[i] = new Vector2(coordinates[i].x, coordinates[i].y);
                    }
                }
            }
            if (result.uv.Length == 0) result.warnings.Add("No UV0. UV texture extraction cannot run on this mesh.");
            if (renderer.HasPropertyBlock()) result.warnings.Add("MaterialPropertyBlock overrides are not included.");
            Material[] materials = renderer.sharedMaterials;
            for (int slot = 0; slot < data.subMeshCount; slot++)
            {
                SubMeshDescriptor description = data.GetSubMesh(slot);
                SubmeshExport part = new SubmeshExport();
                part.materialIndex = slot;
                part.topology = description.topology.ToString();
                part.triangles = new int[0];
                if (description.topology == MeshTopology.Triangles)
                {
                    using (NativeArray<int> indices = new NativeArray<int>(description.indexCount, Allocator.Temp))
                    {
                        data.GetIndices(indices, slot, true);
                        part.triangles = indices.ToArray();
                    }
                }
                else result.warnings.Add("Submesh " + slot + " is not triangles. Triangle extraction skipped.");
                if (slot < materials.Length && materials[slot] != null) ReadMaterial(part, materials[slot]);
                else result.warnings.Add("Submesh " + slot + " has no matching material slot.");
                result.submeshes.Add(part);
            }
        }
        return result;
    }

    static void ReadMaterial(SubmeshExport part, Material material)
    {
        part.material = material.name;
        part.shader = material.shader.name;
        foreach (string property in material.GetTexturePropertyNames())
        {
            Texture texture = material.GetTexture(property);
            if (texture == null) continue;
            part.textures.Add(new TextureReference {
                property = property, path = AssetDatabase.GetAssetPath(texture),
                type = texture.GetType().Name, wrapU = texture.wrapModeU.ToString(), wrapV = texture.wrapModeV.ToString(),
                scale = material.GetTextureScale(property), offset = material.GetTextureOffset(property)
            });
        }
        // Known base-color conventions. Other shader textures remain in textures.
        string selected = null;
        if (part.shader.StartsWith("Universal Render Pipeline/")) selected = "_BaseMap";
        else if (part.shader == "Standard" || part.shader == "Standard (Specular setup)") selected = "_MainTex";
        if (selected != null && material.HasProperty(selected))
        {
            part.baseTextureSelection = "Known shader convention, assumes UV0. Custom shader transforms are not evaluated.";
            part.textureProperty = selected;
            part.texturePath = AssetDatabase.GetAssetPath(material.GetTexture(selected));
            part.textureScale = material.GetTextureScale(selected);
            part.textureOffset = material.GetTextureOffset(selected);
        }
        else part.baseTextureSelection = "Unknown. All texture references are recorded without assuming which one represents base color or which UV channel it uses.";
    }
}
