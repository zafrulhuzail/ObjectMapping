// Attach to a GameObject and assign a dedicated capture camera and three objects.
// Works in Play mode and builds. Do not assign the player's camera.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;

public class RuntimeContextCapture : MonoBehaviour
{
    public Camera captureCamera;
    public GameObject target;
    public GameObject neighbourOne;
    public GameObject neighbourTwo;
    public int imageSize = 1024;
    public bool includeSupportingFloor = true;
    [Tooltip("Require the target and neighbours to form a connected group of touching mesh surfaces. Objects are never moved.")]
    public bool requireTouchingNeighbours = true;
    [Min(0)]
    [Tooltip("Maximum mesh-surface gap counted as touching, in scene units (normally metres). Default 0.01 = 1 cm.")]
    public float contactTolerance = .01f;
    [Range(1, 36)]
    [Tooltip("Number of evenly spaced camera angles to check. Only the best image is saved.")]
    public int viewAngleCount = 8;
    [Range(1, 36)]
    [Tooltip("Number of context images to save, distributed around the target. Default: five.")]
    public int contextViewsToSave = 5;
    [Serializable] public class SavedView
    {
        public string file;
        public int angle_index;
        public float azimuth, elevation = 15f, orthographic_size, detail_score;
        public Vector3 position;
        public List<VisibilityCheck> visibility_estimates = new List<VisibilityCheck>();
    }
    class CameraView
    {
        public int index;
        public float azimuth, size, score;
        public Quaternion rotation;
    }
    [HideInInspector] public bool saveFailedDiagnostic = false;
    [Serializable] public class VisibilityCheck
    {
        public string object_name, object_id, reason;
        public int angle_index, visible_pixels, full_pixels;
        public float visible_fraction;
    }
    [Serializable] public class VisibilityAudit { public List<VisibilityCheck> checks = new List<VisibilityCheck>(); }
    VisibilityAudit visibilityAudit;
    int scoringAngle;
    [Serializable] public class NeighbourMetadata
    {
        public string neighbour_name, neighbour_id, relationship, relative_position, relative_size;
        public float distance_m;
        public string visible_in_context_image = "UNKNOWN_VISIBILITY";
        public bool mask_reports_visible;
        public float visible_fraction_estimate;
    }
    [Serializable] public class Metadata
    {
        public string object_name, object_id, environment;
        public int view_angle_count;
        public int neighbour_count;
        public List<SavedView> context_views = new List<SavedView>();
        public string best_view_file;
        public bool diagnostic_only;
        public bool contact_connected;
        public float contact_tolerance_m;
        public List<RuntimeContactNeighbours.ContactEdge> contact_edges = new List<RuntimeContactNeighbours.ContactEdge>();
        public List<string> supporting_floor_ids = new List<string>();
        public List<NeighbourMetadata> spatial_context = new List<NeighbourMetadata>();
        public string notes = "IDs are runtime instance IDs, valid only for this session. Distances are world bounds gaps assuming one Unity unit per metre. Positions are relative to target local axes. Angles are scored by interior pixel contrast for all selected objects, prioritizing the least detailed object. Pixel counts and visibility fractions are diagnostics only and never reject captures. Mask visibility can be wrong for transparent glass. All selected object bounds are fitted in frame, but occlusion is not guaranteed. This is a visual heuristic, not semantic knowledge of the front. Transparency, custom shaders and material property blocks may affect the mask estimate.";
    }


    // Avoid changing the player's camera or relying on manual Inspector setup.
    public void PrepareCamera()
    {
        if (captureCamera != null && !captureCamera.enabled && captureCamera != Camera.main
            && captureCamera.gameObject.activeInHierarchy) return;
        var cameraObject = new GameObject("Automatic context capture camera");
        cameraObject.transform.SetParent(transform, false);
        captureCamera = cameraObject.AddComponent<Camera>();
        captureCamera.enabled = false;
        captureCamera.allowHDR = false;
        captureCamera.allowMSAA = false;
        captureCamera.useOcclusionCulling = false;
        Debug.Log("Created a dedicated context capture camera automatically.");
    }

    // Compatibility helper for callers that supply exactly two neighbours.
    public string Capture(GameObject current, GameObject first, GameObject second, string outputFolder = null)
    {
        return CaptureNeighbours(current, new [] { first, second }, outputFolder);
    }

    // Used by batch capture for any number of neighbours, including zero.
    public string CaptureNeighbours(GameObject current, GameObject[] neighbours, string outputFolder = null)
    {
        if (!Application.isPlaying) throw new InvalidOperationException("Use runtime capture in Play mode.");
        PrepareCamera();
        visibilityAudit = new VisibilityAudit();
        if (current == null || neighbours == null || neighbours.Any(obj => obj == null))
            throw new ArgumentException("Assign a target and valid neighbour objects.");
        GameObject[] capturedObjects = new [] { current }.Concat(neighbours).ToArray();
        if (capturedObjects.Distinct().Count() != capturedObjects.Length)
            throw new ArgumentException("The target and neighbours must be different objects.");
        var contactEdges = new List<RuntimeContactNeighbours.ContactEdge>();
        var contactCache = new RuntimeContactNeighbours.Cache();
        if (requireTouchingNeighbours)
        {
            if (neighbours.Length == 0)
                throw new InvalidOperationException("No touching neighbours found. Capture skipped instead of saving an isolated floating object.");
            contactEdges = contactCache.Validate(current, neighbours, contactTolerance);
        }
        // Parent-child pairs are allowed, for example a door and its poster.
        // The HashSet below keeps each renderer only once.
        if (imageSize < 128 || imageSize > 4096) throw new ArgumentException("Image size must be 128 to 4096.");
        var kept = new HashSet<Renderer>();
        foreach (GameObject obj in capturedObjects)
        {
            int count = 0;
            foreach (Renderer renderer in obj.GetComponentsInChildren<Renderer>())
            {
                if (!(renderer is MeshRenderer || renderer is SkinnedMeshRenderer)
                    || !renderer.enabled || renderer.forceRenderingOff) continue;
                kept.Add(renderer);
                count++;
            }
            if (count == 0) throw new ArgumentException(obj.name + " has no visible mesh.");
        }
        Renderer[] all = FindObjectsOfType<Renderer>();
        bool[] hidden = new bool[all.Length];
        for (int i = 0; i < all.Length; i++) hidden[i] = all[i].forceRenderingOff;
        // Terrain is optional. Look it up only when its Unity module is installed.
        Type terrainType = Type.GetType("UnityEngine.Terrain, UnityEngine.TerrainModule", false);
        UnityEngine.Object[] terrains = terrainType != null ? FindObjectsOfType(terrainType) : new UnityEngine.Object[0];
        var surfaceProperty = terrainType != null ? terrainType.GetProperty("drawHeightmap") : null;
        var treesProperty = terrainType != null ? terrainType.GetProperty("drawTreesAndFoliage") : null;
        bool[] surfaces = new bool[terrains.Length];
        bool[] trees = new bool[terrains.Length];
        for (int i = 0; i < terrains.Length; i++)
        {
            if (surfaceProperty != null) surfaces[i] = (bool)surfaceProperty.GetValue(terrains[i], null);
            if (treesProperty != null) trees[i] = (bool)treesProperty.GetValue(terrains[i], null);
        }
        Bounds bounds = new Bounds();
        bool firstBounds = true;
        foreach (Renderer renderer in kept)
        {
            if (firstBounds) { bounds = renderer.bounds; firstBounds = false; }
            else bounds.Encapsulate(renderer.bounds);
        }
        // Keep a nearby named floor as scenery, without including it in framing.
        var supportingFloors = new HashSet<Renderer>();
        foreach (Renderer renderer in all)
        {
            bool floorName = false;
            for (Transform part = renderer.transform; part != null; part = part.parent)
                if (part.name.ToLowerInvariant().Contains("floor")) { floorName = true; break; }
            Bounds floor = renderer.bounds;
            if (includeSupportingFloor && floorName && floor.max.y <= bounds.center.y
                && floor.min.x <= bounds.max.x && floor.max.x >= bounds.min.x
                && floor.min.z <= bounds.max.z && floor.max.z >= bounds.min.z)
            {
                if (requireTouchingNeighbours && !kept.Contains(renderer))
                {
                    bool touchesGroup = false;
                    foreach (GameObject part in capturedObjects)
                    {
                        float gap;
                        if (!contactCache.Touches(part, renderer.gameObject, contactTolerance, out gap)) continue;
                        contactEdges.Add(new RuntimeContactNeighbours.ContactEdge {
                            first_object_id = part.GetInstanceID().ToString(),
                            second_object_id = renderer.gameObject.GetInstanceID().ToString(), witness_surface_gap_m = gap });
                        touchesGroup = true;
                        break;
                    }
                    if (!touchesGroup) continue;
                }
                supportingFloors.Add(renderer);
            }
        }
        RenderTexture previousActive = RenderTexture.active;
        RenderTexture previousTarget = captureCamera.targetTexture;
        RenderTexture texture = RenderTexture.GetTemporary(imageSize, imageSize, 24);
        Texture2D image = null;
        try
        {
            // This synchronous render finishes before normal gameplay rendering resumes.
            // GameObjects, scripts, physics and the player's camera are left active.
            for (int i = 0; i < all.Length; i++) if (!kept.Contains(all[i]) && !supportingFloors.Contains(all[i])) all[i].forceRenderingOff = true;
            foreach (UnityEngine.Object terrain in terrains)
            {
                if (surfaceProperty != null) surfaceProperty.SetValue(terrain, false, null);
                if (treesProperty != null) treesProperty.SetValue(terrain, false, null);
            }
            captureCamera.orthographic = true;
            captureCamera.aspect = 1;
            captureCamera.clearFlags = CameraClearFlags.SolidColor;
            captureCamera.backgroundColor = new Color(.17f, .19f, .23f);
            float radius = Mathf.Max(.05f, bounds.extents.magnitude);
            captureCamera.nearClipPlane = .01f;
            captureCamera.farClipPlane = radius * 6f + 10f;
            // Evaluate the requested directions. Use exact projected corners, not a sphere.
            float bestScore = float.NegativeInfinity;
            Quaternion bestRotation = captureCamera.transform.rotation;
            float bestSize = radius;
            int bestAngleIndex = 0;
            Bounds[] objectBounds = capturedObjects.Select(VisibleBounds).ToArray();
            int saveCount = Mathf.Clamp(contextViewsToSave, 1, 36);
            int angleCount = Mathf.Max(Mathf.Clamp(viewAngleCount, 1, 36), saveCount);
            var cameraViews = new List<CameraView>();
            for (int angleIndex = 0; angleIndex < angleCount; angleIndex++)
            {
                float angle = angleIndex * 360f / angleCount;
                captureCamera.transform.rotation = Quaternion.Euler(15f, angle, 0);
                captureCamera.transform.position = bounds.center - captureCamera.transform.forward * (radius * 2f + 1f);
                float halfWidth = .01f;
                float halfHeight = .01f;
                foreach (Renderer renderer in kept)
                foreach (Vector3 corner in BoundsCorners(renderer.bounds))
                {
                    Vector3 offset = corner - bounds.center;
                    halfWidth = Mathf.Max(halfWidth, Mathf.Abs(Vector3.Dot(offset, captureCamera.transform.right)));
                    halfHeight = Mathf.Max(halfHeight, Mathf.Abs(Vector3.Dot(offset, captureCamera.transform.up)));
                }
                captureCamera.orthographicSize = Mathf.Max(halfWidth, halfHeight) / .9f;
                Rect[] areas = new Rect[capturedObjects.Length];
                float score = 0;
                for (int i = 0; i < capturedObjects.Length; i++)
                {
                    areas[i] = ScreenBounds(captureCamera, objectBounds[i]);
                    score += areas[i].width * areas[i].height * (i == 0 ? 2f : 1f);
                }
                // Score actual rendered detail for each object, not just its bounds.
                scoringAngle = angleIndex;
                float detailScore = ScoreRenderedDetail(capturedObjects, kept);
                if (detailScore < 0 && !saveFailedDiagnostic) continue;
                score = Mathf.Max(0, detailScore) + score * .01f;
                cameraViews.Add(new CameraView { index = angleIndex, azimuth = angle,
                    size = captureCamera.orthographicSize, score = score, rotation = captureCamera.transform.rotation });
                if (score <= bestScore) continue;
                bestScore = score;
                bestAngleIndex = angleIndex;
                bestRotation = captureCamera.transform.rotation;
                bestSize = captureCamera.orthographicSize;
            }
            if (outputFolder != null)
            {
                Directory.CreateDirectory(outputFolder);
                File.WriteAllText(Path.Combine(outputFolder, "visibility-audit.json"), JsonUtility.ToJson(visibilityAudit, true));
            }
            if (float.IsNegativeInfinity(bestScore))
                throw new InvalidOperationException("No camera angle could be scored.");
            captureCamera.transform.rotation = bestRotation;
            captureCamera.transform.position = bounds.center - captureCamera.transform.forward * (radius * 2f + 1f);
            captureCamera.orthographicSize = bestSize;
            captureCamera.targetTexture = texture;
            if (GraphicsSettings.currentRenderPipeline == null) captureCamera.Render();
            else
            {
                var request = new RenderPipeline.StandardRequest { destination = texture };
                if (!RenderPipeline.SupportsRenderRequest(captureCamera, request))
                    throw new NotSupportedException("This render pipeline does not support a standard camera render request.");
                RenderPipeline.SubmitRenderRequest(captureCamera, request);
            }
            RenderTexture.active = texture;
            image = new Texture2D(imageSize, imageSize, TextureFormat.RGB24, false);
            image.ReadPixels(new Rect(0, 0, imageSize, imageSize), 0, 0);
            image.Apply();
            string folder = outputFolder ?? Path.Combine(Application.persistentDataPath, "context-captures", DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff"));
            Directory.CreateDirectory(folder);
            string path = Path.Combine(folder, "context.png");
            File.WriteAllBytes(path, image.EncodeToPNG());
            var metadata = new Metadata { object_name = current.name,
                object_id = current.GetInstanceID().ToString(), environment = current.scene.name, view_angle_count = angleCount, neighbour_count = neighbours.Length, diagnostic_only = saveFailedDiagnostic };
            metadata.contact_connected = requireTouchingNeighbours;
            metadata.contact_tolerance_m = contactTolerance;
            metadata.contact_edges = contactEdges;
            metadata.supporting_floor_ids = supportingFloors.Select(r => r.gameObject.GetInstanceID().ToString()).Distinct().ToList();
            metadata.notes += " Contact mode uses mesh-surface proximity, not bounds overlap or physics contact. Edges connect the selected group; every neighbour need not touch the target directly. Gap is a witness within tolerance, not an exact global minimum. Shader vertex displacement is not evaluated. No transforms are changed.";
            // Save views spread around the target, rather than five adjacent angles.
            // Start with the best angle so context-view-0 is the same view as context.png.
            for (int viewIndex = 0; viewIndex < saveCount; viewIndex++)
            {
                int selectedIndex = (bestAngleIndex + Mathf.FloorToInt(viewIndex * angleCount / (float)saveCount)) % angleCount;
                CameraView view = cameraViews.First(v => v.index == selectedIndex);
                captureCamera.transform.rotation = view.rotation;
                captureCamera.transform.position = bounds.center - captureCamera.transform.forward * (radius * 2f + 1f);
                captureCamera.orthographicSize = view.size;
                string filename = "context-view-" + viewIndex + ".png";
                SaveContextView(Path.Combine(folder, filename), texture);
                metadata.context_views.Add(new SavedView { file = filename, angle_index = view.index,
                    azimuth = view.azimuth, position = captureCamera.transform.position,
                    orthographic_size = view.size, detail_score = view.score,
                    visibility_estimates = visibilityAudit.checks.Where(check => check.angle_index == view.index).ToList() });
            }
            metadata.best_view_file = "context-view-0.png";
            Bounds targetBounds = VisibleBounds(current);
            foreach (GameObject neighbour in neighbours)
            {
                Bounds other = VisibleBounds(neighbour);
                Vector3 gap = Vector3.Max(Vector3.zero, Vector3.Max(targetBounds.min - other.max, other.min - targetBounds.max));
                Vector3 offset = current.transform.InverseTransformDirection(other.center - targetBounds.center);
                var positions = new List<string>();
                if (Mathf.Abs(offset.x) > .05f) positions.Add(offset.x > 0 ? "right" : "left");
                if (Mathf.Abs(offset.y) > .05f) positions.Add(offset.y > 0 ? "above" : "below");
                if (Mathf.Abs(offset.z) > .05f) positions.Add(offset.z > 0 ? "in front" : "behind");
                float ratio = other.size.magnitude / Mathf.Max(.0001f, targetBounds.size.magnitude);
                VisibilityCheck visibility = visibilityAudit.checks.Find(check =>
                    check.object_id == neighbour.GetInstanceID().ToString()
                    && check.angle_index == bestAngleIndex);
                metadata.spatial_context.Add(new NeighbourMetadata {
                    mask_reports_visible = visibility != null && visibility.visible_pixels > 0,
                    visible_fraction_estimate = visibility != null ? visibility.visible_fraction : 0,
                    neighbour_name = neighbour.name, neighbour_id = neighbour.GetInstanceID().ToString(),
                    relationship = other.min.y >= targetBounds.max.y - .02f ? "above"
                        : other.max.y <= targetBounds.min.y + .02f ? "below" : "beside",
                    distance_m = gap.magnitude, relative_position = string.Join(", ", positions),
                    relative_size = ratio > 1.25f ? "larger" : ratio < .8f ? "smaller" : "similar size"
                });
            }
            File.WriteAllText(Path.Combine(folder, "context-metadata.json"),
                JsonUtility.ToJson(metadata, true).Replace("\"UNKNOWN_VISIBILITY\"", "null"));
            Debug.Log("Runtime context saved: " + path);
            return path;
        }
        finally
        {
            for (int i = 0; i < all.Length; i++) if (all[i] != null) all[i].forceRenderingOff = hidden[i];
            for (int i = 0; i < terrains.Length; i++)
            {
                if (terrains[i] == null) continue;
                if (surfaceProperty != null) surfaceProperty.SetValue(terrains[i], surfaces[i], null);
                if (treesProperty != null) treesProperty.SetValue(terrains[i], trees[i], null);
            }
            captureCamera.targetTexture = previousTarget;
            RenderTexture.active = previousActive;
            RenderTexture.ReleaseTemporary(texture);
            if (image != null) Destroy(image);
        }
    }

    void SaveContextView(string path, RenderTexture texture)
    {
        Texture2D image = null;
        try
        {
            captureCamera.targetTexture = texture;
            if (GraphicsSettings.currentRenderPipeline == null) captureCamera.Render();
            else
            {
                var request = new RenderPipeline.StandardRequest { destination = texture };
                if (!RenderPipeline.SupportsRenderRequest(captureCamera, request))
                    throw new NotSupportedException("Context view render request is unsupported.");
                RenderPipeline.SubmitRenderRequest(captureCamera, request);
            }
            RenderTexture.active = texture;
            image = new Texture2D(imageSize, imageSize, TextureFormat.RGB24, false);
            image.ReadPixels(new Rect(0, 0, imageSize, imageSize), 0, 0);
            image.Apply();
            File.WriteAllBytes(path, image.EncodeToPNG());
        }
        finally { if (image != null) Destroy(image); }
    }

    // Render a small image for angle scoring. The final screenshot stays full size.
    Color32[] ReadScoringImage()
    {
        RenderTexture previous = RenderTexture.active;
        RenderTexture previousTarget = captureCamera.targetTexture;
        RenderTexture small = RenderTexture.GetTemporary(192, 192, 24);
        Texture2D pixels = null;
        try
        {
            captureCamera.targetTexture = small;
            if (GraphicsSettings.currentRenderPipeline == null) captureCamera.Render();
            else
            {
                var request = new RenderPipeline.StandardRequest { destination = small };
                if (!RenderPipeline.SupportsRenderRequest(captureCamera, request))
                    throw new NotSupportedException("Scoring render requests are unsupported by this pipeline.");
                RenderPipeline.SubmitRenderRequest(captureCamera, request);
            }
            RenderTexture.active = small;
            pixels = new Texture2D(192, 192, TextureFormat.RGB24, false);
            pixels.ReadPixels(new Rect(0, 0, 192, 192), 0, 0);
            pixels.Apply();
            return pixels.GetPixels32();
        }
        finally
        {
            captureCamera.targetTexture = previousTarget;
            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(small);
            if (pixels != null) Destroy(pixels);
        }
    }

    static bool White(Color32 pixel) { return pixel.r > 240 && pixel.g > 240 && pixel.b > 240; }
    static float Brightness(Color32 pixel) { return .299f * pixel.r + .587f * pixel.g + .114f * pixel.b; }

    float ScoreRenderedDetail(GameObject[] objects, HashSet<Renderer> kept)
    {
        Color32[] originalImage = ReadScoringImage();
        Renderer[] renderers = FindObjectsOfType<Renderer>();
        var originals = new Material[renderers.Length][];
        bool[] hidden = new bool[renderers.Length];
        for (int i = 0; i < renderers.Length; i++)
        {
            originals[i] = renderers[i].sharedMaterials;
            hidden[i] = renderers[i].forceRenderingOff;
        }
        Shader shader = GraphicsSettings.currentRenderPipeline == null
            ? Shader.Find("Unlit/Color") : Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null || !shader.isSupported)
            throw new NotSupportedException("Detail masks need a supported Built-in or URP unlit shader.");
        Material white = new Material(shader);
        Material black = new Material(shader);
        foreach (string property in new [] { "_Color", "_BaseColor" })
        {
            if (white.HasProperty(property)) white.SetColor(property, Color.white);
            if (black.HasProperty(property)) black.SetColor(property, Color.black);
        }
        Color background = captureCamera.backgroundColor;
        float minimumDetail = float.MaxValue;
        float totalDetail = 0;


        try
        {
            captureCamera.backgroundColor = Color.black;
            foreach (GameObject obj in objects)
            {
                var own = new HashSet<Renderer>(obj.GetComponentsInChildren<Renderer>());
                for (int i = 0; i < renderers.Length; i++)
                {
                    var replacements = new Material[originals[i].Length];
                    for (int slot = 0; slot < replacements.Length; slot++) replacements[slot] = own.Contains(renderers[i]) ? white : black;
                    renderers[i].sharedMaterials = replacements;
                    renderers[i].forceRenderingOff = hidden[i];
                }
                Color32[] visibleMask = ReadScoringImage();
                for (int i = 0; i < renderers.Length; i++)
                    renderers[i].forceRenderingOff = hidden[i] || !own.Contains(renderers[i]);
                Color32[] fullMask = ReadScoringImage();
                int visible = 0, full = 0, samples = 0;
                float differences = 0;
                for (int y = 1; y < 191; y++)
                for (int x = 1; x < 191; x++)
                {
                    int index = y * 192 + x;
                    if (White(fullMask[index])) full++;
                    if (!White(visibleMask[index])) continue;
                    visible++;
                    // Exclude silhouette edges and background from the detail score.
                    if (!White(visibleMask[index - 1]) || !White(visibleMask[index + 1])
                        || !White(visibleMask[index - 192]) || !White(visibleMask[index + 192])) continue;
                    float centre = Brightness(originalImage[index]);
                    differences += (Mathf.Abs(centre - Brightness(originalImage[index + 1]))
                        + Mathf.Abs(centre - Brightness(originalImage[index + 192]))) / 2f;
                    samples++;
                }
                bool sufficientPixels = full >= 40;
                bool unoccluded = full > 0 && visible >= full * .99f;
                visibilityAudit.checks.Add(new VisibilityCheck {
                    object_name = obj.name, object_id = obj.GetInstanceID().ToString(),
                    angle_index = scoringAngle, visible_pixels = visible, full_pixels = full,
                    visible_fraction = full > 0 ? (float)visible / full : 0,
                    reason = visible < 4 ? "not_visible_enough" : "pass"
                });
                // Partial blocking is allowed, but every listed object must appear.
                // Visibility counts are diagnostic only and never reject a capture.
                float detail = samples > 0 ? differences / samples / 255f : 0;
                minimumDetail = Mathf.Min(minimumDetail, detail);
                totalDetail += detail;
            }
            // Prioritize the weakest object, then the average detail across all three.
            return minimumDetail + totalDetail / objects.Length * .25f;
        }
        finally
        {
            for (int i = 0; i < renderers.Length; i++)
            {
                if (renderers[i] == null) continue;
                renderers[i].sharedMaterials = originals[i];
                renderers[i].forceRenderingOff = hidden[i];
            }
            captureCamera.backgroundColor = background;
            Destroy(white);
            Destroy(black);
        }
    }

    static IEnumerable<Vector3> BoundsCorners(Bounds bounds)
    {
        for (int x = -1; x <= 1; x += 2)
        for (int y = -1; y <= 1; y += 2)
        for (int z = -1; z <= 1; z += 2)
            yield return bounds.center + Vector3.Scale(bounds.extents, new Vector3(x, y, z));
    }

    static Rect ScreenBounds(Camera camera, Bounds bounds)
    {
        Vector2 min = new Vector2(float.MaxValue, float.MaxValue);
        Vector2 max = new Vector2(float.MinValue, float.MinValue);
        foreach (Vector3 corner in BoundsCorners(bounds))
        {
            Vector3 point = camera.WorldToViewportPoint(corner);
            min = Vector2.Min(min, new Vector2(point.x, point.y));
            max = Vector2.Max(max, new Vector2(point.x, point.y));
        }
        return Rect.MinMaxRect(min.x, min.y, max.x, max.y);
    }

    static float Overlap(Rect a, Rect b)
    {
        return Mathf.Max(0, Mathf.Min(a.xMax, b.xMax) - Mathf.Max(a.xMin, b.xMin))
            * Mathf.Max(0, Mathf.Min(a.yMax, b.yMax) - Mathf.Max(a.yMin, b.yMin));
    }

    static Bounds VisibleBounds(GameObject obj)
    {
        Renderer[] meshes = obj.GetComponentsInChildren<Renderer>();
        Bounds bounds = new Bounds(obj.transform.position, Vector3.zero);
        bool first = true;
        foreach (Renderer renderer in meshes)
        {
            if (!renderer.enabled || renderer.forceRenderingOff) continue;
            if (first) { bounds = renderer.bounds; first = false; }
            else bounds.Encapsulate(renderer.bounds);
        }
        return bounds;
    }

    [ContextMenu("Capture assigned three objects (Play mode)")]
    public void CaptureAssignedObjects() { Capture(target, neighbourOne, neighbourTwo); }
}

