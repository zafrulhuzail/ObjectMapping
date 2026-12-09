using System;
using System.Collections.Generic;
using UnityEngine;

// Stores editor-prepared stable IDs as serialized object references for builds.
// No object name or predicted category is used to resolve a target.
public class SemanticObjectRegistry : MonoBehaviour
{
    [Serializable] public class Entry { public string object_id; public GameObject target; }
    public string scene_id;
    public List<Entry> objects = new List<Entry>();

    public static bool TryResolve(string sceneId, string objectId, out GameObject target)
    {
        target = null;
        foreach (SemanticObjectRegistry registry in FindObjectsOfType<SemanticObjectRegistry>(true))
        {
            if (registry.scene_id != sceneId) continue;
            foreach (Entry entry in registry.objects)
            {
                if (entry.object_id != objectId || entry.target == null) continue;
                if (target != null && target != entry.target)
                {
                    Debug.LogWarning("Stable ID is ambiguous across loaded scene instances.");
                    target = null;
                    return false;
                }
                target = entry.target;
            }
        }
        return target != null;
    }
}
