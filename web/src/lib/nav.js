export function go(id) {
  if (window.location.hash !== `#${id}`) window.location.hash = id;
}

// Open a question in another view (default: Lens).
export function openQuestion(setQuestion, text, view = 'lens') {
  setQuestion(text);
  go(view);
}
