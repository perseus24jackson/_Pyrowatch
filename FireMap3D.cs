// FireMap3D.cs – Places color-coded fire markers on a 3D globe at real GPS coords
// Attach to the Globe GameObject; assign markerPrefab, popupPrefab in Inspector

using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using TMPro;

public class FireMap3D : MonoBehaviour {
    [Header("Prefabs")]
    [SerializeField] GameObject markerPrefab;   // sphere with glow material
    [SerializeField] GameObject popupPrefab;    // world-space canvas

    [Header("Globe")]
    [SerializeField] float globeRadius = 5f;

    readonly List<GameObject> _markers = new();
    GameObject _activePopup;

    void OnEnable()  { FireData.Instance.OnDataUpdated += Refresh; }
    void OnDisable() { FireData.Instance.OnDataUpdated -= Refresh; }

    void Start() {
        if (FireData.Instance != null) Refresh();
    }

    void Refresh() {
        foreach (var m in _markers) Destroy(m);
        _markers.Clear();

        foreach (var hs in FireData.Instance.Hotspots) {
            var pos    = LatLonToSphere(hs.lat, hs.lon);
            var marker = Instantiate(markerPrefab, pos, Quaternion.LookRotation(pos));
            marker.transform.SetParent(transform);

            // Scale by FRP
            float s = Mathf.Lerp(0.05f, 0.18f, hs.frp / 200f);
            marker.transform.localScale = Vector3.one * s;

            // Color by risk
            if (marker.TryGetComponent<Renderer>(out var rend))
                rend.material.color = FireData.RiskColor(hs.risk_level);

            // Click handler
            var hsCopy = hs;
            var clk = marker.AddComponent<MarkerClickHandler>();
            clk.Init(hsCopy, ShowPopup);

            _markers.Add(marker);
        }
    }

    void ShowPopup(FireHotspot hs, Vector3 worldPos) {
        if (_activePopup != null) Destroy(_activePopup);
        _activePopup = Instantiate(popupPrefab, worldPos + worldPos.normalized * 0.3f,
                                   Quaternion.identity);
        var tmp = _activePopup.GetComponentInChildren<TMP_Text>();
        if (tmp != null) tmp.text =
            $"<b>{hs.id}</b>\n" +
            $"Risk: <color=#{ColorToHex(FireData.RiskColor(hs.risk_level))}>{hs.risk_level}</color>\n" +
            $"Score: {hs.risk_score:F1}\n" +
            $"Temp: {hs.temperature:F0}°C  Wind: {hs.wind_speed:F0}km/h\n" +
            $"FRP: {hs.frp:F1} MW  Brightness: {hs.brightness:F0}K\n" +
            $"Satellite: {hs.satellite}\n" +
            $"Time: {hs.acquisition_time}";
    }

    Vector3 LatLonToSphere(float lat, float lon) {
        float phi   = Mathf.Deg2Rad * (90f - lat);
        float theta = Mathf.Deg2Rad * lon;
        return new Vector3(
            globeRadius * Mathf.Sin(phi) * Mathf.Cos(theta),
            globeRadius * Mathf.Cos(phi),
            globeRadius * Mathf.Sin(phi) * Mathf.Sin(theta)
        );
    }

    static string ColorToHex(Color c) =>
        ColorUtility.ToHtmlStringRGB(c);
}

// Simple click component added at runtime
public class MarkerClickHandler : MonoBehaviour {
    FireHotspot _hs;
    System.Action<FireHotspot, Vector3> _cb;
    public void Init(FireHotspot hs, System.Action<FireHotspot, Vector3> cb) {
        _hs = hs; _cb = cb;
    }
    void OnMouseDown() => _cb?.Invoke(_hs, transform.position);
}
