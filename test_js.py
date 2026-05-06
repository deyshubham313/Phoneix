import streamlit as st

HTML = """
<div id="test-btn" style="padding: 20px; background: red; color: white; cursor: pointer; text-align: center;">
    CLICK ME (Wait for script)
</div>

<template id="test-script-data">
    console.log("Script executed!");
    document.getElementById('test-btn').onclick = function() {
        alert("Hello from main window!");
        document.getElementById('test-btn').innerHTML = "CLICKED!";
    };
</template>

<img src onerror="
  if (!window.testScriptInjected) {
    window.testScriptInjected = true;
    var s = document.createElement('script');
    s.innerHTML = document.getElementById('test-script-data').innerHTML;
    document.body.appendChild(s);
  }
" style="display:none;">
"""

st.markdown(HTML, unsafe_allow_html=True)
