using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Events;
using UnityEngine.Networking;

// Optional NPC integration. It emits a possible match, never executes its actions.
public class SemanticSearchNPCClient : MonoBehaviour
{
    public string serviceUrl = "http://127.0.0.1:8765/search";
    public SemanticObjectRegistry registry;
    public string evidenceMode = "A";
    public int candidateCount = 2;
    [Serializable] public class MatchEvent : UnityEvent<GameObject> { }
    public MatchEvent onPossibleMatch = new MatchEvent();
    [Serializable] class Query { public string query,scene_id,evidence_mode,reranking_mode="gemma"; public int top_k; }
    [Serializable] class Match { public string object_id,scene_id,status; }
    [Serializable] class Response { public Match best_match; public string reranking_stage; public string[] uncertainties; }

    public IEnumerator Search(string query)
    {
        if (registry == null) { Debug.LogWarning("Assign the prepared stable ID registry."); yield break; }
        var body = new Query { query=query,scene_id=registry.scene_id,evidence_mode=evidenceMode,top_k=candidateCount };
        using (var request = new UnityWebRequest(serviceUrl, "POST"))
        {
            request.uploadHandler = new UploadHandlerRaw(System.Text.Encoding.UTF8.GetBytes(JsonUtility.ToJson(body)));
            request.downloadHandler = new DownloadHandlerBuffer();
            request.SetRequestHeader("Content-Type", "application/json");
            request.timeout = 180;
            yield return request.SendWebRequest();
            if (request.result != UnityWebRequest.Result.Success) { Debug.LogWarning(request.error); yield break; }
            var response = JsonUtility.FromJson<Response>(request.downloadHandler.text);
            GameObject target;
            if (response.best_match != null && response.best_match.status == "possible_match"
                && SemanticObjectRegistry.TryResolve(response.best_match.scene_id, response.best_match.object_id, out target))
                onPossibleMatch.Invoke(target);
            else Debug.Log("No supported selection. Check retrieval result and uncertainty. CLIP baseline is still available from the API.");
        }
    }
}
