import streamlit as st
import streamlit.components.v1 as components

html_code = """
<!DOCTYPE html>
<html>
<body>
<button id="btn">Click to Unlock</button>
<script>
  function sendMessageToStreamlitClient(type, data) {
    window.parent.postMessage({
      isStreamlitMessage: true,
      type: type,
      ...data
    }, "*");
  }
  sendMessageToStreamlitClient("streamlit:componentReady", {apiVersion: 1});
  sendMessageToStreamlitClient("streamlit:setFrameHeight", {height: 50});
  
  document.getElementById("btn").onclick = function() {
    sendMessageToStreamlitClient("setComponentValue", { value: "unlocked" });
  };
</script>
</body>
</html>
"""

val = components.html(html_code, height=100)
st.write(f"Component returned: {val}")
