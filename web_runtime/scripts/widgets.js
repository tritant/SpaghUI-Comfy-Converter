// ComfyUI `ComfyWidgets` facade: create LiteGraph-style widgets on a bridge node.
function numberWidget(node, inputName, inputData) {
  const options = inputData?.[1] ?? {};
  return { widget: node.addWidget("number", inputName, options.default ?? 0, () => {}, { ...options }) };
}

export const ComfyWidgets = {
  INT: numberWidget,
  FLOAT: numberWidget,
  BOOLEAN(node, inputName, inputData) {
    return { widget: node.addWidget("toggle", inputName, Boolean(inputData?.[1]?.default), () => {}, inputData?.[1] ?? {}) };
  },
  STRING(node, inputName, inputData) {
    const options = inputData?.[1] ?? {};
    if (!options.multiline) return { widget: node.addWidget("text", inputName, options.default ?? "", () => {}, options) };
    const element = document.createElement("textarea");
    element.value = options.default ?? "";
    element.placeholder = options.placeholder ?? inputName;
    element.style.cssText = "width:100%;min-height:60px;box-sizing:border-box";
    const widget = node.addDOMWidget(inputName, "customtext", element, {
      getValue: () => element.value, setValue: value => { element.value = value ?? ""; },
    });
    element.addEventListener("input", () => widget.callback?.(element.value));
    return { widget };
  },
  COMBO(node, inputName, inputData) {
    const values = Array.isArray(inputData?.[0]) ? inputData[0] : inputData?.[1]?.options ?? [];
    return { widget: node.addWidget("combo", inputName, inputData?.[1]?.default ?? values[0], () => {}, { values }) };
  },
};

export function addValueControlWidget() {
  return null;
}

export function addValueControlWidgets() {
  return [];
}

export default ComfyWidgets;
