#!/usr/bin/env swift
import Foundation
import CoreGraphics
import CoreText
import ImageIO
import UniformTypeIdentifiers

let width = 1920, height = 1060
let output = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ?? "Documentation", isDirectory: true)
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
func color(_ hex: String) -> CGColor {
    let n = UInt32(hex, radix: 16)!
    return CGColor(red: CGFloat((n >> 16) & 255)/255, green: CGFloat((n >> 8) & 255)/255,
                   blue: CGFloat(n & 255)/255, alpha: 1)
}
func escape(_ s: String) -> String { s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;") }
var svg = """
<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1060" viewBox="0 0 1920 1060" role="img" aria-labelledby="title desc">
<title id="title">Movio V0.3 conversational pipeline</title>
<desc id="desc">Swift controls Nemotron Lightning and four tools, including Super VL frame inspection. The side panel shows the system instructions and tool examples. Every turn requires an image, inspected only on demand.</desc>
<rect width="1920" height="1060" fill="#f6f7fa"/>
"""
context.setFillColor(color("f6f7fa")); context.fill(CGRect(x: 0, y: 0, width: width, height: height))
func text(_ value: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat = 24, bold: Bool = false, ink: String = "263343") {
    let font = CTFontCreateWithName((bold ? "Helvetica-Bold" : "Helvetica") as CFString, size, nil)
    let attrs = [kCTFontAttributeName: font, kCTForegroundColorAttributeName: color(ink)] as CFDictionary
    let string = CFAttributedStringCreate(nil, value as CFString, attrs)!
    context.textPosition = CGPoint(x: x, y: CGFloat(height)-y)
    CTLineDraw(CTLineCreateWithAttributedString(string), context)
    svg += "<text x=\"\(x)\" y=\"\(y)\" font-family=\"Helvetica,Arial,sans-serif\" font-size=\"\(size)\" font-weight=\"\(bold ? 700 : 400)\" fill=\"#\(ink)\">\(escape(value))</text>\n"
}
func line(_ points: [(CGFloat,CGFloat)], arrow: Bool = true, dashed: Bool = false, ink: String = "738095") {
    context.setStrokeColor(color(ink)); context.setFillColor(color(ink)); context.setLineWidth(2.5)
    context.setLineDash(phase: 0, lengths: dashed ? [8,6] : [])
    context.beginPath()
    context.move(to: CGPoint(x: points[0].0, y: CGFloat(height)-points[0].1))
    for point in points.dropFirst() { context.addLine(to: CGPoint(x: point.0, y: CGFloat(height)-point.1)) }
    context.strokePath()
    svg += "<polyline points=\"" + points.map { "\($0.0),\($0.1)" }.joined(separator: " ") + "\" fill=\"none\" stroke=\"#\(ink)\" stroke-width=\"2.5\"" + (dashed ? " stroke-dasharray=\"8 6\"" : "") + "/>\n"
    if arrow, points.count > 1 {
        let tip = points.last!, prev = points[points.count-2]
        let angle = atan2(tip.1-prev.1, tip.0-prev.0)
        let a = (tip.0-13*cos(angle-0.45), tip.1-13*sin(angle-0.45))
        let b = (tip.0-13*cos(angle+0.45), tip.1-13*sin(angle+0.45))
        context.beginPath(); context.move(to: CGPoint(x: tip.0, y: CGFloat(height)-tip.1))
        context.addLine(to: CGPoint(x: a.0, y: CGFloat(height)-a.1)); context.addLine(to: CGPoint(x: b.0, y: CGFloat(height)-b.1)); context.closePath(); context.fillPath()
        svg += "<polygon points=\"\(tip.0),\(tip.1) \(a.0),\(a.1) \(b.0),\(b.1)\" fill=\"#\(ink)\"/>\n"
    }
}
func node(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ fill: String, _ title: String, _ lines: [String]) {
    let rect = CGRect(x: x, y: CGFloat(height)-y-h, width: w, height: h)
    context.setFillColor(color(fill)); context.addPath(CGPath(roundedRect: rect, cornerWidth: 16, cornerHeight: 16, transform: nil)); context.fillPath()
    svg += "<rect x=\"\(x)\" y=\"\(y)\" width=\"\(w)\" height=\"\(h)\" rx=\"16\" fill=\"#\(fill)\"/>\n"
    text(title,x+24,y+38,28,bold:true)
    for (i, value) in lines.enumerated() { text(value,x+24,y+72+CGFloat(i)*29,22) }
}
text("Movio V0.3",60,65,46,bold:true)
text("Swift controls the turn, tools and image upload.",60,107,25)

node(420,156,520,110,"e4eaf3","Required text + image",["Screenshot now · stream capture later","Keep the frozen image on device by default"])
node(420,322,520,110,"dceee9","Swift harness + orchestrator",["Validate inputs and tool proposals","Own execution, budgets and cancellation"])
node(60,535,500,130,"e9e0f6","Nemotron Lightning  /  NVIDIA",["Text, frame metadata and tool evidence","Proposes tools or returns final text"])
node(620,535,645,190,"e0ebf7","Tools Swift executes",["Local play knowledge · search sourced excerpts","Tavily web search · after local lookup","Frame inspection · Super VL receives pixels on demand","GoEmotions · local, once per automatic prompt"])
node(420,844,520,130,"dceee9","Output: final text + user mood",["App: Kokoro / Apple speech fallback","macOS CLI: JSON with evidence and trace"])

line([(680,266),(680,322)])
line([(455,432),(455,495),(292,495),(292,535)])
line([(318,535),(318,510),(483,510),(483,432)])
line([(865,432),(865,495),(935,495),(935,535)])
line([(966,535),(966,480),(895,480),(895,432)])
line([(680,432),(680,465),(584,465),(584,803),(680,803),(680,844)])
text("final answer + local mood",710,811,21)

node(1318,156,550,818,"f0eaf8","Harness reference",[])
text("System instructions · summary",1344,246,25,bold:true)
text("Movio is a film and theatre companion.",1344,282,22)
text("Answer warmly and ground production facts.",1344,315,22)
text("Local knowledge first. Inspect only when needed.",1344,348,22)
text("Available tools and example arguments",1344,418,25,bold:true)
text("search_play_knowledge",1344,473,23,bold:true)
text("{\"query\":\"author\",\"max_results\":3}",1344,505,21)
text("search_web",1344,573,23,bold:true)
text("{\"query\":\"production venue and dates\"}",1344,605,21)
text("inspect_current_frame",1344,673,23,bold:true)
text("{\"question\":\"What is visible on the left?\"}",1344,705,21)
text("classify_user_mood",1344,773,23,bold:true)
text("{}  ·  uses the actual prompt and caches the result",1344,805,21)
text("Full runtime prompt is linked in PIPELINE.md.",1344,925,21)
svg += "</svg>\n"
try svg.write(to: output.appendingPathComponent("movio-v03-pipeline.svg"), atomically: true, encoding: .utf8)
let image = context.makeImage()!
let destination = CGImageDestinationCreateWithURL(output.appendingPathComponent("movio-v03-pipeline.png") as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(destination,image,nil)
precondition(CGImageDestinationFinalize(destination))
print("Generated pipeline SVG and PNG in \(output.path)")
