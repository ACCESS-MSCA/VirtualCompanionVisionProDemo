# Movio V0.3 pipeline

![Movio V0.3 pipeline with harness reference side panel](movio-v03-pipeline.png)

[Editable SVG](movio-v03-pipeline.svg) · Regenerate with `swift Scripts/generate_pipeline.swift Documentation`.

Every accepted V0.3 turn requires text and a decodable image. Swift freezes the image for the turn. Lightning receives the request and frame metadata. Only an approved `inspect_current_frame` call sends image pixels to Super VL. Automatic stream-frame capture is future work.

`AgentHarness` owns the Swift orchestrator, tool validation, execution, budgets and cancellation. The orchestrator calls Lightning for tool proposals and final text. Frame inspection sends only the selected image and focused question to Super VL, then returns bounded observations to Lightning. Swift runs GoEmotions locally once for the current prompt in automatic mode, caches the result, and attaches it to the output. Manual mood or disabled automatic mood skips the classifier. A native mood tool call with empty arguments reads the cached estimate without reclassifying.

The reference side panel is part of the diagram. It summarizes the [runtime system instructions](../Packages/MovioAgent/Sources/MovioAgent/Resources/movio-system-v0.3.txt) and shows the registered tools and valid example arguments.
