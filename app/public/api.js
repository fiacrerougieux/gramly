const key = "gramly-session";
const token = new URLSearchParams(location.hash.slice(1)).get("token");
if (token) {
  history.replaceState(null, "", location.pathname);
  sessionStorage.setItem(key, token);
}

export async function apiFetch(route, options = {}) {
  const url = new URL(route, location.origin);
  if (url.origin !== location.origin || !url.pathname.startsWith("/api/")) {
    throw new Error("Invalid API route");
  }
  const headers = new Headers(options.headers);
  headers.set("Authorization", "Bearer " + sessionStorage.getItem(key));
  const response = await fetch(url, { ...options, headers, redirect: "error", mode: "same-origin" });
  if (response.status === 401) {
    document.body.textContent = "To connect, open the full private link printed in the Gramly terminal.";
    throw new Error("Session expired");
  }
  return response;
}
