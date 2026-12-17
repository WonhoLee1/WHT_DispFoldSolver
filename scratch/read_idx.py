import json
idx = json.load(open(r"D:/PythonCodeStudy/wht_p2_1/dispsolver/io/abaqus_keyword_index.json", encoding="utf-8"))
kws = idx["keywords"]
controls = kws["CONTROLS"]
print("levels:", controls.get("levels"))
print("data_type:", controls.get("data_type"))
print("assembly_supported:", controls.get("assembly_supported"))
print("usages count:", len(controls.get("usages", [])))
u = controls["usages"][0]
print("usage keys:", list(u))
for key in ("description", "notes", "subject", "rules", "applicability"):
    if key in u:
        print(key, ":", json.dumps(u[key])[:1500])
