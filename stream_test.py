import requests
import re
from urllib.parse import urljoin
import urllib3

# Suppress the harmless SSL warning to keep our terminal clean
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def get_hls_stream(url):
    print(f"Connecting to {url}...")
    try:
        response = requests.get(url, timeout=10, verify=False) 
        
        # Updated Regex: Looks for ANY string ending in .m3u8, even without https://
        m3u8_pattern = re.compile(r'([^\s"\'<>]+?\.m3u8[^\s"\'<>]*)')
        matches = m3u8_pattern.findall(response.text)

        if matches:
            # urljoin will safely combine the parent URL and the stream path
            full_stream_url = urljoin(url, matches[0])
            return full_stream_url
        return None

    except Exception as e:
        print(f"Error: {e}")
        return None

camera_portal = "https://appcasecam.ddns.net/rpi3/cam4/"
stream_url = get_hls_stream(camera_portal)

if stream_url:
    print(f"SUCCESS! Found Stream URL: {stream_url}")
else:
    print("FAILED. The page might be using JavaScript to hide the link, or it requires a login.")