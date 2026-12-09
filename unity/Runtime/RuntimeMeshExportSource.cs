using UnityEngine;
// Keeps the original mesh available when Unity replaces renderer meshes with static batches.
[DisallowMultipleComponent]
public class RuntimeMeshExportSource : MonoBehaviour
{
    public Mesh originalMesh;
}
