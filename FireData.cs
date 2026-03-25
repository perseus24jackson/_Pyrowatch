// FireData.cs – Unity C# Script
// Singleton: fetches live fire data from PyroWatch FastAPI every 30 seconds
// Attach to an empty GameObject called "FireDataManager"

using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;

[System.Serializable]
public class FireHotspot {
    public string id;
    public float  lat, lon, brightness, frp, risk_score;
    public float  ndvi, drought_index, wind_speed, humidity, temperature;
    public string confidence, satellite, acquisition_time, risk_level;
}

[System.Serializable]
class FireListWrapper { public List<FireHotspot> items; }

public class FireData : MonoBehaviour {
    public static FireData Instance { get; private set; }
    public List<FireHotspot> Hotspots { get; private set; } = new();
    public event Action OnDataUpdated;

    [Header("API")]
    [SerializeField] string apiBase = "http://localhost:8000";
    [SerializeField] float  refreshInterval = 30f;

    void Awake() {
        if (Instance != null) { Destroy(gameObject); return; }
        Instance = this;
        DontDestroyOnLoad(gameObject);
    }

    void Start() {
        StartCoroutine(FetchLoop());
    }

    IEnumerator FetchLoop() {
        while (true) {
            yield return StartCoroutine(FetchFires());
            yield return new WaitForSeconds(refreshInterval);
        }
    }

    IEnumerator FetchFires() {
        string url = $"{apiBase}/fires?days=1";
        using var req = UnityWebRequest.Get(url);
        yield return req.SendWebRequest();

        if (req.result == UnityWebRequest.Result.Success) {
            string json = $"{{\"items\":{req.downloadHandler.text}}}";
            var wrapper = JsonUtility.FromJson<FireListWrapper>(json);
            Hotspots = wrapper.items;
            OnDataUpdated?.Invoke();
            Debug.Log($"[FireData] Loaded {Hotspots.Count} hotspots");
        } else {
            Debug.LogWarning($"[FireData] Fetch failed: {req.error}");
        }
    }

    // Color-code by risk level
    public static Color RiskColor(string level) => level switch {
        "EXTREME"  => new Color(0.9f, 0.1f, 0.1f),
        "HIGH"     => new Color(1.0f, 0.4f, 0.0f),
        "MODERATE" => new Color(1.0f, 0.8f, 0.0f),
        "LOW"      => new Color(0.2f, 0.8f, 0.2f),
        _          => Color.grey,
    };
}
