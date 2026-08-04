import sys

try:
    import webview
    
    # Create and open a functional GUI window
    window = webview.create_window('Testing pywebview', 'https://flowrl.com')
    webview.start()
    
except ImportError:
    print("Error: pywebview is not installed in this environment.")
except Exception as e:
    print(f"Import succeeded, but GUI failed to open: {e}")