using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

// Exports every GameObject, including inactive objects and empty parents.
public static class SceneObjectExport
{
    [Serializable]
    public class SceneData
    {
        public string scene;
        public List<ObjectData> objects = new List<ObjectData>();
    }

    [Serializable]
    public class ObjectData
    {
        public string name;
        public int instanceID;
        public string globalObjectID;
        public string captureID;
        public bool activeInHierarchy;
        public float[] worldPosition;
        public float[] localPosition;
        public float[] localRotationEuler;
        public float[] localScale;
        public float[] boundsCenter;
        public float[] boundsSize;
        public bool hasRendererBounds;
        public long triangleCount;
        public long vertexCount;
        public List<string> components = new List<string>();
        public List<ColliderData> colliders = new List<ColliderData>();
        public List<RigidbodyData> rigidbodies = new List<RigidbodyData>();
        public List<JointData> joints = new List<JointData>();
        public List<MaterialData> materials = new List<MaterialData>();
        [NonSerialized] public List<ObjectData> children = new List<ObjectData>();
    }

    [Serializable]
    public class ColliderData
    {
        public string colliderType;
        public bool enabled;
        public bool isTrigger;
        public bool isMeshCollider;
        public bool isConvex;
    }

    [Serializable]
    public class RigidbodyData
    {
        public float rigidbodyMass;
        public bool isKinematic;
    }

    [Serializable]
    public class JointData
    {
        public string jointType;
        public float[] hingeAxis;
        public bool usesHingeLimits;
        public float[] hingeLimits;
    }

    [Serializable]
    public class MaterialData
    {
        public string name;
        public string matPath;
        public string shader;
        public float[] materialColor;
        public bool hasMetallic;
        public float materialMetallic;
        public bool hasSmoothness;
        public float materialSmoothness;
        public List<TextureData> textures = new List<TextureData>();
    }

    [Serializable]
    public class TextureData
    {
        public string shaderProperty;
        public string assetPath;
    }

    [MenuItem("Object Mapping/Export GameObject hierarchy")]
    public static void ExportActiveScene()
    {
        Scene scene = SceneManager.GetActiveScene();
        if (scene.isDirty || string.IsNullOrEmpty(scene.path))
        {
            Debug.LogError("Save the scene before exporting its GameObjects.");
            return;
        }

        Export(scene);
    }

    public static void RunBatch()
    {
        try
        {
            string scenePath = null;
            string[] arguments = Environment.GetCommandLineArgs();
            for (int index = 0; index < arguments.Length - 1; index++)
            {
                if (arguments[index] == "-exportScene")
                {
                    scenePath = arguments[index + 1];
                }
            }
            Scene scene;
            if (string.IsNullOrEmpty(scenePath))
            {
                scene = SceneManager.GetActiveScene();
            }
            else
            {
                scene = EditorSceneManager.OpenScene(scenePath);
            }
            if (!scene.IsValid() || !scene.isLoaded || string.IsNullOrEmpty(scene.path))
            {
                throw new InvalidOperationException("Open a saved scene or supply -exportScene with its asset path.");
            }
            Export(scene);
            EditorApplication.Exit(0);
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    static void Export(Scene scene)
    {
        string path = Path.GetFullPath(Path.Combine(Application.dataPath, "../../asset-metadata/gameobject-hierarchy.json"));
        ExportTo(scene, path);
    }

    // Automation supplies an explicit destination instead of assuming a scene folder.
    public static void ExportTo(Scene scene, string path)
    {
        var data = new SceneData();
        data.scene = scene.path;
        foreach (GameObject root in scene.GetRootGameObjects())
        {
            data.objects.Add(ReadObject(root));
        }

        // JsonUtility limits deeply nested objects. Write each node as a separate
        // JSON fragment, then add its children to build the complete hierarchy.
        var json = new StringBuilder();
        json.Append("{\"scene\":").Append(Quote(scene.path)).Append(",\"objects\":[");
        WriteObjects(json, data.objects);
        json.Append("]}");

        Directory.CreateDirectory(Path.GetDirectoryName(path));
        File.WriteAllText(path, json.ToString());
        Debug.Log("GameObject hierarchy exported to " + path);
    }

    static string Quote(string value)
    {
        return "\"" + value.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
    }

    static void WriteObjects(StringBuilder json, List<ObjectData> objects)
    {
        for (int index = 0; index < objects.Count; index++)
        {
            if (index > 0) json.Append(',');
            ObjectData item = objects[index];
            string fields = JsonUtility.ToJson(item, true).TrimEnd();
            json.Append(fields, 0, fields.Length - 1);
            json.Append(",\"children\":[");
            WriteObjects(json, item.children);
            json.Append("]}");
        }
    }

    static ObjectData ReadObject(GameObject gameObject)
    {
        Transform transform = gameObject.transform;
        var data = new ObjectData();
        data.name = gameObject.name;
        data.instanceID = gameObject.GetInstanceID();
        data.globalObjectID = GlobalObjectId.GetGlobalObjectIdSlow(gameObject).ToString();
        using (var hash = SHA256.Create())
        {
            byte[] bytes = hash.ComputeHash(Encoding.UTF8.GetBytes(data.globalObjectID));
            data.captureID = "o-" + BitConverter.ToString(bytes).Replace("-", "").ToLowerInvariant().Substring(0, 16);
        }
        data.activeInHierarchy = gameObject.activeInHierarchy;
        data.worldPosition = Values(transform.position);
        data.localPosition = Values(transform.localPosition);
        data.localRotationEuler = Values(transform.localEulerAngles);
        data.localScale = Values(transform.localScale);

        Bounds bounds = new Bounds();
        var materialsSeen = new HashSet<Material>();
        foreach (Renderer renderer in gameObject.GetComponents<Renderer>())
        {
            if (data.hasRendererBounds) bounds.Encapsulate(renderer.bounds);
            else bounds = renderer.bounds;
            data.hasRendererBounds = true;
            foreach (Material material in renderer.sharedMaterials)
            {
                if (material != null && materialsSeen.Add(material))
                {
                    data.materials.Add(ReadMaterial(material));
                }
            }
        }
        if (data.hasRendererBounds)
        {
            data.boundsCenter = Values(bounds.center);
            data.boundsSize = Values(bounds.size);
        }

        foreach (MeshFilter filter in gameObject.GetComponents<MeshFilter>())
        {
            AddMeshCounts(data, filter.sharedMesh);
        }
        foreach (SkinnedMeshRenderer renderer in gameObject.GetComponents<SkinnedMeshRenderer>())
        {
            AddMeshCounts(data, renderer.sharedMesh);
        }
        foreach (Component component in gameObject.GetComponents<Component>())
        {
            if (component == null)
            {
                data.components.Add("Missing script");
                continue;
            }
            data.components.Add(component.GetType().Name);
            if (component is Collider collider)
            {
                var entry = new ColliderData();
                entry.colliderType = collider.GetType().Name;
                entry.enabled = collider.enabled;
                entry.isTrigger = collider.isTrigger;
                if (collider is MeshCollider meshCollider)
                {
                    entry.isMeshCollider = true;
                    entry.isConvex = meshCollider.convex;
                }
                data.colliders.Add(entry);
            }
            if (component is Rigidbody body)
            {
                data.rigidbodies.Add(new RigidbodyData { rigidbodyMass = body.mass, isKinematic = body.isKinematic });
            }
            if (component is Joint joint)
            {
                var entry = new JointData();
                entry.jointType = joint.GetType().Name;
                if (joint is HingeJoint hinge)
                {
                    entry.hingeAxis = Values(hinge.axis);
                    entry.usesHingeLimits = hinge.useLimits;
                    entry.hingeLimits = new float[] { hinge.limits.min, hinge.limits.max };
                }
                data.joints.Add(entry);
            }
        }
        foreach (Transform child in transform)
        {
            data.children.Add(ReadObject(child.gameObject));
        }
        return data;
    }

    static void AddMeshCounts(ObjectData data, Mesh mesh)
    {
        if (mesh == null) return;
        data.vertexCount += mesh.vertexCount;
        // Count triangle indices without copying the mesh's vertex or index arrays.
        for (int index = 0; index < mesh.subMeshCount; index++)
        {
            if (mesh.GetTopology(index) == MeshTopology.Triangles)
            {
                data.triangleCount += mesh.GetIndexCount(index) / 3;
            }
        }
    }

    static MaterialData ReadMaterial(Material material)
    {
        var data = new MaterialData();
        data.name = material.name;
        data.matPath = AssetDatabase.GetAssetPath(material);
        data.shader = material.shader == null ? "" : material.shader.name;
        string colorProperty = material.HasProperty("_BaseColor") ? "_BaseColor" : "_Color";
        if (material.HasProperty(colorProperty))
        {
            Color color = material.GetColor(colorProperty);
            data.materialColor = new float[] { color.r, color.g, color.b, color.a };
        }
        data.hasMetallic = material.HasProperty("_Metallic");
        if (data.hasMetallic) data.materialMetallic = material.GetFloat("_Metallic");

        string smoothnessProperty = material.HasProperty("_Smoothness") ? "_Smoothness" : "_Glossiness";
        data.hasSmoothness = material.HasProperty(smoothnessProperty);
        if (data.hasSmoothness) data.materialSmoothness = material.GetFloat(smoothnessProperty);
        foreach (string property in material.GetTexturePropertyNames())
        {
            Texture texture = material.GetTexture(property);
            if (texture == null) continue;
            data.textures.Add(new TextureData { shaderProperty = property, assetPath = AssetDatabase.GetAssetPath(texture) });
        }
        return data;
    }

    static float[] Values(Vector3 vector)
    {
        return new float[] { vector.x, vector.y, vector.z };
    }
}
