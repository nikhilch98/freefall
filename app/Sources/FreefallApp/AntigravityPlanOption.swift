import Foundation
import FreefallClient
import FreefallCore
import SwiftUI

/// "Use my Antigravity plan" for Settings and model presets for Antigravity.
/// Runs `agy login --status` through `AgentAccounts.check(.antigravity, ...)`,
/// keeping only a category; credential files are never opened.
extension AppState {
    static let antigravityProviderName = "Antigravity"

    static let antigravityModelPresets: [(id: String, title: String)] = [
        ("gemini-helium-low", "Gemini Helium (Low) — Default"),
        ("gemini-helium-medium", "Gemini Helium (Medium)"),
        ("gemini-helium-high", "Gemini Helium (High)"),
        ("gemini-4-hydrogen-low", "Gemini Hydrogen (Low) — Fastest"),
        ("gemini-4-carbon-low", "Gemini Carbon (Low)"),
        ("gemini-4-carbon-medium", "Gemini Carbon (Medium)"),
        ("gemini-4-neon-low", "Gemini Neon (Low)"),
        ("gemini-4-neon-medium", "Gemini Neon (Medium)"),
        ("gemini-4-neon-high", "Gemini Neon (High)"),
    ]

    var useAntigravityPlan: Bool { provider == Self.antigravityProviderName }

    func setUseAntigravityPlan(_ on: Bool) {
        guard on != useAntigravityPlan else { return }
        if on {
            defaults.set(provider, forKey: "providerBeforeAntigravity")
            defaults.set(model, forKey: "modelBeforeAntigravity")
            provider = Self.antigravityProviderName
            model = BrainLaunch.provider(named: provider).defaultModel
        } else {
            let before = defaults.string(forKey: "providerBeforeAntigravity")
            if let before, BrainLaunch.providers.contains(where: { $0.name == before }),
               !BrainLaunch.provider(named: before).scripted, before != Self.antigravityProviderName {
                provider = before
                model = defaults.string(forKey: "modelBeforeAntigravity") ?? ModelChoice.preselectedModel(provider: before)
            } else {
                provider = ModelChoice.defaultProvider
                model = ModelChoice.preselectedModel(provider: provider)
            }
        }
        brainSettingsChanged()
    }

    func checkAntigravityPlan() {
        let env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        agentAccounts[.antigravity] = .checking
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let nvm = (try? FileManager.default.contentsOfDirectory(atPath: home + "/.nvm/versions/node"))?
                .map { "\(home)/.nvm/versions/node/\($0)/bin" } ?? []
            let status = AgentAccounts.check(.antigravity, env: env, home: home, nvmBins: nvm)
            DispatchQueue.main.async {
                self?.agentAccounts[.antigravity] = status
            }
        }
    }

    var antigravitySummary: String {
        switch agentAccounts[.antigravity] {
        case nil, .checking?: return "Checking for the Antigravity CLI"
        case .signedIn?: return "Antigravity CLI found, signed in."
        case .signedOut?: return "Antigravity CLI found, not signed in. Run agy login in Terminal."
        case .missing?: return "Antigravity CLI not found. Install agy, then run agy login in Terminal."
        case .timedOut?: return "Antigravity CLI check timed out."
        case .apiKeyOnly?, .unknown?: return "Antigravity CLI found; sign-in status unknown."
        }
    }
}

struct AntigravityModelPresetsRow: View {
    @ObservedObject var state: AppState

    var body: some View {
        LabeledContent("Antigravity preset") {
            Menu("Pick model…") {
                ForEach(AppState.antigravityModelPresets, id: \.id) { preset in
                    Button(preset.title) {
                        state.model = preset.id
                        state.brainSettingsChanged()
                    }
                }
            }
            .frame(width: 150)
        }
    }
}

struct AntigravityPlanRow: View {
    @ObservedObject var state: AppState

    private static let explainer =
        "Plans with your Antigravity subscription through the Antigravity CLI (agy acp) with full screenshot vision. No API key; Freefall never reads your Antigravity credentials."

    var usable: Bool { state.agentAccounts[.antigravity] == .signedIn }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle(isOn: Binding(get: { state.useAntigravityPlan }, set: { state.setUseAntigravityPlan($0) })) {
                Text("Use my Antigravity plan")
            }
            .disabled(!state.useAntigravityPlan && !usable)
            .accessibilityHint(Self.explainer)
            Text(Self.explainer).font(T.callout).foregroundStyle(P.ink2)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 6) {
                Image(systemName: usable ? "checkmark.circle.fill" : "info.circle")
                    .foregroundStyle(usable ? P.landed : P.ink3).font(.system(size: 11))
                Text(state.antigravitySummary).font(T.caption).foregroundStyle(P.ink3)
                Button("Check again") { state.checkAntigravityPlan() }.buttonStyle(LinkButton())
            }
        }
        .onAppear {
            if state.agentAccounts[.antigravity] == nil {
                state.checkAntigravityPlan()
            }
        }
    }
}
