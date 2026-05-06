import io

src = r'c:/Users/deysh/Desktop/rise_project_v2/ui/components.py'
with io.open(src, encoding='utf-8') as f:
    content = f.read()

# Find the LOCK_SCREEN section marker
marker = '# LOCK SCREEN'
idx = content.find(marker)
# Go back to find the line start (the # === line before it)
line_start = content.rfind('\n', 0, idx) + 1

# Cut everything from there to end, replace with clean version
new_tail = '''# ===============================================================================
# LOCK SCREEN - visual backdrop only (CSS in MAIN_CSS; mic JS in app.py via stc.html)
# ===============================================================================
LOCK_SCREEN_HTML = """
<div class="lock-wrap">
  <div id="lockOrb"></div>
  <div id="lockTitle">PHOENIX</div>
  <div id="lockSub">Neural Intelligence System v2.0</div>
  <div id="lockHint">&#x1F512; Type the code below, or click the mic</div>
</div>
"""

# Legacy aliases
NEURAL_NETWORK_3D_ANIMATION = HERO_3D_ANIMATION
PHOENIX_ORB_HTML = RISE_ORB_HTML
SIDEBAR_MODULE_CARD = ""
'''

new_content = content[:line_start] + new_tail
with io.open(src, 'w', encoding='utf-8') as f:
    f.write(new_content)
print('Done. New length:', len(new_content))
