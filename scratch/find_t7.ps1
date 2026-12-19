Get-ChildItem -Path "D:\PythonCodeStudy\wht_p2_1\benchmark_element\reference_abaqus_docs" -Filter "*controls*" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name
