// ComfyUI `ui.js` helpers ($el, ComfyDialog) used by extensions.
export function $el(tag, propsOrChildren, children) {
  const [name, ...classes] = tag.split(".");
  const element = document.createElement(name || "div");
  if (classes.length) element.classList.add(...classes);
  let props = propsOrChildren;
  if (Array.isArray(propsOrChildren) || propsOrChildren instanceof Element || typeof propsOrChildren === "string") {
    children = propsOrChildren;
    props = null;
  }
  if (props) {
    const { parent, $, dataset, style, ...rest } = props;
    if (dataset) Object.assign(element.dataset, dataset);
    if (style) Object.assign(element.style, style);
    Object.assign(element, rest);
    if (parent) parent.append(element);
    if ($) $(element);
  }
  if (children != null) {
    for (const child of Array.isArray(children) ? children : [children]) {
      element.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
  }
  return element;
}

export class ComfyDialog {
  constructor() {
    this.element = $el("div", { style: {
      position: "fixed", inset: "10% 20%", zIndex: 10000, background: "#1f2733", color: "#dde",
      border: "1px solid #4a5a70", borderRadius: "8px", padding: "12px", overflow: "auto", display: "none",
    } });
    this.textElement = $el("div", { parent: this.element });
    $el("button", { parent: this.element, textContent: "Close", onclick: () => this.close() });
    document.body.append(this.element);
  }

  show(html) {
    if (typeof html === "string") this.textElement.innerHTML = html;
    else this.textElement.replaceChildren(...(Array.isArray(html) ? html : [html]));
    this.element.style.display = "block";
  }

  close() {
    this.element.style.display = "none";
  }
}

export default { $el, ComfyDialog };
