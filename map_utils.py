import folium
import requests
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
import streamlit as st
from streamlit_folium import st_folium

# Default centre — Kampala, Uganda
DEFAULT_LAT  = 0.3476
DEFAULT_LON  = 32.5825
DEFAULT_CITY = "Kampala, Uganda"

# Two Overpass endpoints — fall back to the second if the first is slow
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def geocode_location(location_name: str) -> tuple | None:
    """Convert a place name to (latitude, longitude) using OpenStreetMap Nominatim."""
    try:
        geolocator = Nominatim(user_agent="med-ai-hospital-finder-ug")
        location = geolocator.geocode(location_name, timeout=15)
        if location:
            return location.latitude, location.longitude
    except (GeocoderTimedOut, GeocoderServiceError):
        pass
    return None


def fetch_hospitals(lat: float, lon: float, radius_km: int = 5) -> list:
    """
    Query the Overpass API for all healthcare facilities within a given radius.
    Uses a broad tag set to capture how Ugandan facilities are mapped in OSM.
    Falls back to a second Overpass server if the first times out.
    """
    radius_m = radius_km * 1000

    # Broad query — catches hospitals, clinics, health centres, pharmacies,
    # dispensaries, and any node/way with a healthcare=* tag.
    # Uganda OSM data often uses healthcare=* rather than amenity=*
    query = f"""
    [out:json][timeout:60];
    (
      node["amenity"="hospital"](around:{radius_m},{lat},{lon});
      way["amenity"="hospital"](around:{radius_m},{lat},{lon});
      node["amenity"="clinic"](around:{radius_m},{lat},{lon});
      way["amenity"="clinic"](around:{radius_m},{lat},{lon});
      node["amenity"="doctors"](around:{radius_m},{lat},{lon});
      way["amenity"="doctors"](around:{radius_m},{lat},{lon});
      node["amenity"="pharmacy"](around:{radius_m},{lat},{lon});
      node["amenity"="health_post"](around:{radius_m},{lat},{lon});
      node["healthcare"](around:{radius_m},{lat},{lon});
      way["healthcare"](around:{radius_m},{lat},{lon});
      node["healthcare:speciality"](around:{radius_m},{lat},{lon});
    );
    out center;
    """

    data = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            response = requests.post(
                endpoint,
                data={"data": query},
                timeout=60
            )
            if response.status_code == 200:
                data = response.json()
                break
        except Exception:
            continue

    if data is None:
        return []

    hospitals = []
    seen = set()   # deduplicate by name + coordinates

    for element in data.get("elements", []):
        if element["type"] == "way":
            lat_h = element.get("center", {}).get("lat")
            lon_h = element.get("center", {}).get("lon")
        else:
            lat_h = element.get("lat")
            lon_h = element.get("lon")

        if lat_h is None or lon_h is None:
            continue

        tags = element.get("tags", {})
        name = (
            tags.get("name") or
            tags.get("name:en") or
            tags.get("operator") or
            "Unnamed Facility"
        )

        # Determine facility type from whichever tag is present
        amenity   = tags.get("amenity", "")
        healthcare = tags.get("healthcare", "")
        ftype = amenity or healthcare or "facility"
        ftype = ftype.replace("_", " ").title()

        # Skip duplicates
        key = f"{name}_{round(lat_h,4)}_{round(lon_h,4)}"
        if key in seen:
            continue
        seen.add(key)

        hospitals.append({
            "name":          name,
            "lat":           lat_h,
            "lon":           lon_h,
            "type":          ftype,
            "phone":         tags.get("phone", tags.get("contact:phone", "")),
            "opening_hours": tags.get("opening_hours", ""),
            "operator":      tags.get("operator", ""),
        })

    # Sort: named facilities first, then by type
    hospitals.sort(key=lambda h: (h["name"] == "Unnamed Facility", h["name"]))
    return hospitals


def build_map(lat: float, lon: float, hospitals: list) -> folium.Map:
    """Build a Folium map centred on the user with colour-coded facility markers."""
    zoom = 14 if len(hospitals) > 0 else 13
    m = folium.Map(location=[lat, lon], zoom_start=zoom, tiles="OpenStreetMap")

    # User location
    folium.Marker(
        location=[lat, lon],
        tooltip="Your Location",
        popup="Your Location",
        icon=folium.Icon(color="blue", icon="home")
    ).add_to(m)

    colour_map = {
        "hospital":   "red",
        "clinic":     "orange",
        "doctors":    "orange",
        "pharmacy":   "green",
        "health post":"purple",
    }

    for h in hospitals:
        colour = colour_map.get(h["type"].lower(), "cadetblue")
        popup_html = f"""
        <div style='font-family: sans-serif; min-width: 200px; line-height: 1.6;'>
            <b style='font-size:14px'>{h['name']}</b><br>
            <span style='color:#666'>{h['type']}</span><br>
            {('🏢 ' + h['operator'] + '<br>') if h['operator'] else ''}
            {('📞 ' + h['phone'] + '<br>') if h['phone'] else ''}
            {('🕐 ' + h['opening_hours'] + '<br>') if h['opening_hours'] else ''}
            <br>
            <a href='https://www.google.com/maps/search/?q={h['lat']},{h['lon']}'
               target='_blank' style='color:#1a73e8'>🗺️ Open in Google Maps</a>
        </div>
        """
        folium.Marker(
            location=[h["lat"], h["lon"]],
            tooltip=h["name"],
            popup=folium.Popup(popup_html, max_width=260),
            icon=folium.Icon(color=colour, icon="plus-sign")
        ).add_to(m)

    return m


def render_hospital_map():
    """
    Full Streamlit UI component for the hospital locator.
    Uses session_state to persist results across Streamlit reruns so the
    map does not disappear after the button click triggers a rerun.
    """
    st.divider()
    st.subheader("🏥 Find Nearest Hospitals & Clinics")
    st.markdown("Enter your location below to find nearby healthcare facilities.")

    # Initialise session state keys on first load
    if "hospital_results" not in st.session_state:
        st.session_state.hospital_results = None
    if "hospital_map_center" not in st.session_state:
        st.session_state.hospital_map_center = None
    if "hospital_search_label" not in st.session_state:
        st.session_state.hospital_search_label = ""

    col1, col2 = st.columns([3, 1])
    with col1:
        location_input = st.text_input(
            "location",
            value=DEFAULT_CITY,
            placeholder="e.g. Kampala, Entebbe, Jinja, Mbarara, Gulu",
            label_visibility="collapsed"
        )
    with col2:
        radius = st.selectbox(
            "Radius",
            options=[2, 5, 10, 20, 50],
            index=2,
            format_func=lambda x: f"{x} km"
        )

    if st.button("🔍 Search", type="primary"):
        with st.spinner(f"Searching for healthcare facilities near {location_input}..."):
            coords = geocode_location(location_input)
            if coords is None:
                st.error(
                    f"Could not locate **{location_input}** on the map. "
                    "Try adding 'Uganda' — for example: 'Mbarara, Uganda'."
                )
                # Clear any previous results so stale data is not shown
                st.session_state.hospital_results = None
            else:
                lat, lon = coords
                hospitals = fetch_hospitals(lat, lon, radius_km=radius)
                # Store results in session state so they survive the rerun
                st.session_state.hospital_results      = hospitals
                st.session_state.hospital_map_center   = (lat, lon)
                st.session_state.hospital_search_label = f"{location_input} ({radius} km)"

    # Render persisted results — this block runs on every rerun, not just after button click
    if st.session_state.hospital_results is not None:
        lat, lon   = st.session_state.hospital_map_center
        hospitals  = st.session_state.hospital_results
        label      = st.session_state.hospital_search_label

        m = build_map(lat, lon, hospitals)
        st_folium(m, width=None, height=520)

        if not hospitals:
            st.warning(
                "No tagged healthcare facilities found in this area. "
                "OpenStreetMap coverage varies across Uganda — try increasing "
                "the radius to 20 or 50 km, or search a larger nearby town."
            )
        else:
            st.success(
                f"**{len(hospitals)} facilit{'y' if len(hospitals) == 1 else 'ies'} "
                f"found near {label}**"
            )
            st.caption("🔴 Hospital  🟠 Clinic / Doctors  🟢 Pharmacy  🟣 Health Post  🔵 Other")

            for i, h in enumerate(hospitals, 1):
                with st.expander(f"{i}. {h['name']}  —  {h['type']}"):
                    if h["operator"]:
                        st.write(f"🏢 Operator: {h['operator']}")
                    if h["phone"]:
                        st.write(f"📞 {h['phone']}")
                    if h["opening_hours"]:
                        st.write(f"🕐 {h['opening_hours']}")
                    st.markdown(
                        f"[🗺️ Open in Google Maps]"
                        f"(https://www.google.com/maps/search/?q={h['lat']},{h['lon']})"
                    )
