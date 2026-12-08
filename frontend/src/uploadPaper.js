export function uploadPaper(api, file) {
  const form = new FormData();
  form.append("file", file);
  return api("/documents/upload", { method: "POST", body: form });
}
