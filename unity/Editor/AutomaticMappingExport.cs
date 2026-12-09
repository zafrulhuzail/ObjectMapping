// Install with SceneObjectExport.cs, ObjectUVExport.cs and MappingObject.cs.
// Python supplies the scene/output paths. There are no office-specific paths.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

[InitializeOnLoad]
public static class AutomaticMappingExport
{
    [Serializable] public class Request
    {
        public string scenePath, outputFolder;
        public int imageSize = 512;
        public int maxObjects;
    }
    [Serializable] public class Bundle
    {
        public string schemaVersion = "1";
        public string scene;
        public List<Item> objects = new List<Item>();
        public List<TextureCopy> textures = new List<TextureCopy>();
        public List<string> warnings = new List<string>();
    }
    [Serializable] public class Item
    {
        public string objectID, name, captureID;
        public float[] center, size;
        public List<string> meshIDs = new List<string>();
        public List<View> views = new List<View>();
    }
    [Serializable] public class View { public string file; public float azimuth, elevation; }
    [Serializable] public class TextureCopy { public string assetPath, file, method; }
    static string Project { get { return Directory.GetParent(Application.dataPath).FullName; } }
    static bool busy;
    static AutomaticMappingExport() { EditorApplication.update += CheckRequest; }

    static void CheckRequest()
    {
        string path = Path.Combine(Project,".mapping-export-request.json");
        if (!File.Exists(path) || busy || EditorApplication.isCompiling || EditorApplication.isUpdating || EditorApplication.isPlayingOrWillChangePlaymode) return;
        busy = true;
        try { RunRequest(path); }
        finally { busy = false; }
    }

    public static void RunBatch()
    {
        string path = null;
        string[] args = Environment.GetCommandLineArgs();
        for (int i=0;i<args.Length-1;i++) if (args[i]=="-mappingRequest") path=args[i+1];
        if (path==null) { EditorApplication.Exit(1); return; }
        bool success = RunRequest(path);
        EditorApplication.Exit(success ? 0 : 1);
    }

    static bool RunRequest(string path)
    {
        Request request = JsonUtility.FromJson<Request>(File.ReadAllText(path));
        Directory.CreateDirectory(request.outputFolder);
        string status = Path.Combine(request.outputFolder,"export-status.json");
        try
        {
            if (request.imageSize<128 || request.imageSize>2048) throw new Exception("imageSize must be between 128 and 2048.");
            Scene current = SceneManager.GetSceneByPath(request.scenePath);
            if (current.IsValid() && current.isLoaded && current.isDirty) throw new Exception("Save the requested scene before exporting. No unsaved scene changes are exported.");
            bool opened = !current.IsValid() || !current.isLoaded;
            Scene previous = SceneManager.GetActiveScene();
            try
            {
                if (opened) current = EditorSceneManager.OpenScene(request.scenePath,OpenSceneMode.Additive);
                SceneManager.SetActiveScene(current);
                Export(current,request);
            }
            finally
            {
                if (previous.IsValid() && previous.isLoaded) SceneManager.SetActiveScene(previous);
                if (opened && current.IsValid() && current.isLoaded) EditorSceneManager.CloseScene(current,true);
            }
            File.WriteAllText(status,"{\"success\":true}");
            return true;
        }
        catch(Exception error)
        {
            string message=error.Message.Replace("\\","\\\\").Replace("\"","\\\"").Replace("\r"," ").Replace("\n"," ");
            File.WriteAllText(status,"{\"success\":false,\"message\":\""+message+"\"}");
            Debug.LogException(error);
            return false;
        }
        finally { if (Path.GetFileName(path)==".mapping-export-request.json") File.Delete(path); }
    }

    static GameObject GroupRoot(Renderer renderer)
    {
        MappingObject marker=renderer.GetComponentInParent<MappingObject>();
        if (marker!=null) return marker.gameObject;
        GameObject prefab=PrefabUtility.GetNearestPrefabInstanceRoot(renderer.gameObject);
        return prefab!=null ? prefab : renderer.gameObject;
    }

    static void Export(Scene scene,Request request)
    {
        string output=request.outputFolder;
        Directory.CreateDirectory(Path.Combine(output,"images"));
        Directory.CreateDirectory(Path.Combine(output,"textures"));
        SceneObjectExport.ExportTo(scene,Path.Combine(output,"gameobject-hierarchy.json"));
        ObjectUVExport.ExportRoots(scene.GetRootGameObjects(),Path.Combine(output,"uv"));
        Bundle bundle=new Bundle { scene=scene.path };
        // Also hide renderers from other loaded scenes during isolated capture.
        Renderer[] all=UnityEngine.Object.FindObjectsOfType<Renderer>(true);
        Renderer[] selected=scene.GetRootGameObjects().SelectMany(r=>r.GetComponentsInChildren<Renderer>())
            .Where(r=>r.enabled && r.bounds.size.sqrMagnitude>.000001f).ToArray();
        var groups=selected.GroupBy(GroupRoot).OrderBy(g=>GlobalObjectId.GetGlobalObjectIdSlow(g.Key).ToString()).ToArray();
        Camera camera=new GameObject("Temporary automatic mapping camera").AddComponent<Camera>();
        camera.fieldOfView=50; camera.aspect=1; camera.nearClipPlane=.001f;
        camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=new Color(.17f,.19f,.23f);
        bool[] states=all.Select(r=>r.forceRenderingOff).ToArray();
        Terrain[] terrains=Terrain.activeTerrains;
        bool[] ground=terrains.Select(t=>t.drawHeightmap).ToArray();
        bool[] trees=terrains.Select(t=>t.drawTreesAndFoliage).ToArray();
        Light[] lights=UnityEngine.Object.FindObjectsOfType<Light>(true);
        bool[] lightStates=lights.Select(l=>l.enabled).ToArray();
        foreach(Light light in lights) if(light.gameObject.scene!=scene) light.enabled=false;
        try
        {
            int count=request.maxObjects>0 ? Mathf.Min(groups.Length,request.maxObjects) : groups.Length;
            for (int i=0;i<count;i++)
            {
                Renderer[] own=groups[i].ToArray();
                Bounds bounds=own[0].bounds;
                foreach(Renderer r in own) bounds.Encapsulate(r.bounds);
                Item item=new Item { objectID=GlobalObjectId.GetGlobalObjectIdSlow(groups[i].Key).ToString(),name=groups[i].Key.name,
                    captureID="object-"+i.ToString("D5"),center=Values(bounds.center),size=Values(bounds.size) };
                foreach(Renderer r in own) if (r is SkinnedMeshRenderer || r.GetComponent<MeshFilter>()!=null)
                    item.meshIDs.Add(GlobalObjectId.GetGlobalObjectIdSlow(r.gameObject).ToString());
                foreach(Renderer r in all) r.forceRenderingOff=!own.Contains(r);
                foreach(Terrain t in terrains) { t.drawHeightmap=false;t.drawTreesAndFoliage=false; }
                for(int v=0;v<5;v++)
                {
                    float azimuth=v<4 ? 45+v*90 : 0;
                    float elevation=v<4 ? 20 : 70;
                    float distance=Mathf.Max(.05f,bounds.extents.magnitude/Mathf.Sin(25*Mathf.Deg2Rad)*1.15f);
                    Vector3 direction=Quaternion.Euler(-elevation,azimuth,0)*Vector3.forward;
                    camera.farClipPlane=Mathf.Max(100,distance*4);
                    camera.transform.position=bounds.center+direction*distance;
                    camera.transform.LookAt(bounds.center);
                    string file="images/"+item.captureID+"-"+v+".png";
                    SaveCamera(camera,Path.Combine(output,file),request.imageSize);
                    item.views.Add(new View {file=file,azimuth=azimuth,elevation=elevation});
                }
                bundle.objects.Add(item);
                Debug.Log("AUTOMATIC_MAPPING_CAPTURE "+(i+1)+"/"+count);
            }
        }
        finally
        {
            for(int i=0;i<all.Length;i++) if(all[i]!=null) all[i].forceRenderingOff=states[i];
            for(int i=0;i<terrains.Length;i++) { terrains[i].drawHeightmap=ground[i];terrains[i].drawTreesAndFoliage=trees[i]; }
            for(int i=0;i<lights.Length;i++) if(lights[i]!=null) lights[i].enabled=lightStates[i];
            UnityEngine.Object.DestroyImmediate(camera.gameObject);
        }
        // Unity decodes its own imported textures, including TGA/PSD and compressed assets.
        HashSet<string> seen=new HashSet<string>();
        foreach(string file in Directory.GetFiles(Path.Combine(output,"uv"),"object-*-uv.json"))
        {
            ObjectUVExport.MeshExport mesh=JsonUtility.FromJson<ObjectUVExport.MeshExport>(File.ReadAllText(file));
            foreach(var part in mesh.submeshes)
            {
                if(string.IsNullOrEmpty(part.texturePath) || !seen.Add(part.texturePath)) continue;
                Texture texture=AssetDatabase.LoadAssetAtPath<Texture>(part.texturePath);
                if(!(texture is Texture2D)) { bundle.warnings.Add("Unsupported base texture type: "+part.texturePath);continue; }
                try
                {
                    string destination="textures/"+Hash(part.texturePath)+".png";
                    SaveTexture(texture,Path.Combine(output,destination));
                    bundle.textures.Add(new TextureCopy {assetPath=part.texturePath,file=destination,
                        method="Unity GPU-decoded base texture to 8-bit RGBA PNG. Custom shader appearance and HDR precision are not reproduced."});
                }
                catch(Exception error) { bundle.warnings.Add("Texture decode failed: "+part.texturePath+": "+error.Message); }
            }
        }
        bundle.warnings.Add("Five fixed world-space views are not verified front/back angles. Grouping uses MappingObject or nearest prefab. Units assumed metres. Relationships and texture crops remain approximate.");
        File.WriteAllText(Path.Combine(output,"bundle.json"),JsonUtility.ToJson(bundle,true));
        Debug.Log("AUTOMATIC_MAPPING_EXPORT_PASS objects="+bundle.objects.Count);
    }

    static float[] Values(Vector3 v) { return new[]{v.x,v.y,v.z}; }
    static string Hash(string text)
    {
        using(var sha=SHA256.Create()) return BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(text))).Replace("-","").ToLowerInvariant().Substring(0,20);
    }
    static void SaveCamera(Camera camera,string path,int size)
    {
        RenderTexture old=RenderTexture.active;
        RenderTexture target=RenderTexture.GetTemporary(size,size,24);
        Texture2D image=new Texture2D(size,size,TextureFormat.RGBA32,false);
        try
        {
            camera.targetTexture=target;camera.Render();RenderTexture.active=target;
            image.ReadPixels(new Rect(0,0,size,size),0,0);image.Apply();File.WriteAllBytes(path,image.EncodeToPNG());
        }
        finally {camera.targetTexture=null;RenderTexture.active=old;RenderTexture.ReleaseTemporary(target);UnityEngine.Object.DestroyImmediate(image);}
    }
    static void SaveTexture(Texture source,string path)
    {
        RenderTexture old=RenderTexture.active;
        RenderTexture target=RenderTexture.GetTemporary(source.width,source.height,0,RenderTextureFormat.ARGB32,RenderTextureReadWrite.sRGB);
        Texture2D image=new Texture2D(source.width,source.height,TextureFormat.RGBA32,false);
        bool oldWrite=GL.sRGBWrite;
        try
        {
            GL.sRGBWrite=QualitySettings.activeColorSpace==ColorSpace.Linear;
            Graphics.Blit(source,target);RenderTexture.active=target;
            image.ReadPixels(new Rect(0,0,source.width,source.height),0,0);image.Apply();File.WriteAllBytes(path,image.EncodeToPNG());
        }
        finally {GL.sRGBWrite=oldWrite;RenderTexture.active=old;RenderTexture.ReleaseTemporary(target);UnityEngine.Object.DestroyImmediate(image);}
    }
}
#endif
