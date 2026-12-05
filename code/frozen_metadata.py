"""Frozen core identity, original entrypoint provenance, and current source layout.

The distributed core is the benchmarked RCR policy: the Exposure rule and the
ready-queue score are switchable and disabled by the benchmarked protocol, the
strengthened release-floor cut family is selectable, and the search layer runs
under an end-to-end event budget.  Entrypoint adapters changed for layout only;
original core/model/control bytes are verified separately instead of relabeling
old hashes as new sources.
"""

FROZEN_POLICY = {
 'beta': 0.25,
 'compact_ties': True,
 'conflict_cuts': True,
 'max_depth': 3,
 'protocol_sha256': '95401594cd7ce16a620f87bb30a997b93a64e8e2c57ad10845791a8e1f6269b7',
 'seconds': 0.1,
 'source_sha256': '0dfb21cb434aa02a8db8fa6f5d4c15c8ba9b3ccf9793e1143e107c1aec4ffe73',
 'version': 'release_conflict_continuation_2026-10-25',
}

ORIGINAL_ENTRYPOINT_SHA256 = {
 'run_model_bench.py': 'e3eedebd539f75f3e7ace019430c604ee67b7b828bcca97ae34488e29c005469',
 'run_rosr.py': '595f5f1ffdd27820d923dc45147e7177564cac202760744f30f105a7f19d95a2',
 'run_rosr_bench.py': '2be12b7a49a274bae347a6f3668a5d1c8057d8dd0957542d2a577ff1cec1d507',
 'run_scale.py': '4d52072834e6a89250d87b0682aa9eb599d34eca1bf52991ef885d3458dbe2a1',
}

PRESERVED_SOURCE_HASHES = {
 'code/baselines/__init__.py': '3acaae92f0d33f1801abdfdc49b13887cb6e03f77dfa0116465070e55942db47',
 'code/baselines/lit_dpso.py': '94aac0b9746e216d940fadc9d9d55af22651207df3c47ed84576303802e291ea',
 'code/baselines/lit_lyapunov.py': 'f89aaba2df30997ad1db082b09d5e4e24187bb209d84cd4c6ff3a2da5f136eb1',
 'code/baselines/value_coalition.py': 'b91a013fb03e265bfc3169164e20107d5685ae10d262af0261216ca1f2943fe5',
 'code/rosr/__init__.py': '7c9684a6aeae16cff67770b8b57608b1d619b91f76ee4a2c4e5f1071d97dcc93',
 'code/rosr/boot.py': '1caa2b328b3cdd44c641aa42561fcce1a52c987aa7b0fc986b27981a4f661af3',
 'code/rosr/capacity.py': 'c2a6943321e553dd1c534eaacc97d6991bfb6481dba77d0573c2872fcaaea1c9',
 'code/rosr/comparison.py': '3e0b417f95b3c47931b669f1b36bf6828e040ab63b82c4e8361eeb3a84a7e942',
 'code/rosr/continuation.py': '5f5665b9618a5f9a206db5a95a669aa560ecdb721ac6c14ff19fc50c987fffbe',
 'code/rosr/core.py': '0c7810b90d3baff6d9807da628cb17ed4b14ae9d21c0bddc8ce3d1709deec354',
 'code/rosr/criteria.py': '1093cf86371e95aa82cd34ca94c9130e4d1def0d83abfb8f2039f11554db260e',
 'code/rosr/edge.py': '6f233ae6f2cf9912bacdc6892e6698c044c35e236009656c0f8183162aa6b6f2',
 'code/rosr/evaluation.py': 'eecc972312a222ce9ea730dc1b9d5990e3b08d2e702cad59ae81384d5a7b241b',
 'code/rosr/network_audit.py': '84be4c80c152bbc484b776162f40c907089e000e869f47f5215179f0971273bb',
 'code/rosr/network_model.py': '5e964b210dd74c2da17da484bbe37292f55a7cd90781687a404b4da4229a3358',
 'code/rosr/policy.py': 'f1c2a4f26b121885530634437d5a2da19094121f93373c4ff2c443681668e9bd',
 'code/rosr/scheduling.py': 'b035af87fb56d2821f0f04084ace7a49e3ce586cbbca2ed447e00b3581d47774',
 'code/rosr/transmission.py': '35bec20de887269af4fa5f0b76b419de389c97a21f64de89e6e36d633f8ec2f1',
 'code/runtime/audit.py': '492b1ccf02ac179db663c761fa9bfa9dc7b1ca45b8aee9bb262eaad3ea149285',
 'code/runtime/common.py': '241ffa232ccfcccc722a37b527921dd8fe0f50f3f33e016e07b5d1be6270def5',
 'code/runtime/model.py': '4568e58e0f9f3e2db63550ac01c06b562a2b3a951750e3d457a1da1d9aec32ff',
 'code/runtime/routing.py': '23164053f0ce13200b3d8cdf657786e63e9a19f35b94955c0e62ab36a03c7a17',
}

EXPECTED_SOURCES = {
 'code/baselines/__init__.py': '3acaae92f0d33f1801abdfdc49b13887cb6e03f77dfa0116465070e55942db47',
 'code/baselines/lit_dpso.py': '94aac0b9746e216d940fadc9d9d55af22651207df3c47ed84576303802e291ea',
 'code/baselines/lit_lyapunov.py': 'f89aaba2df30997ad1db082b09d5e4e24187bb209d84cd4c6ff3a2da5f136eb1',
 'code/baselines/value_coalition.py': 'b91a013fb03e265bfc3169164e20107d5685ae10d262af0261216ca1f2943fe5',
 'code/bootstrap.py': '630e93351bb4112739345afa46ee130561c5c5c3dd422071e63a44de168636a7',
 'code/rosr/__init__.py': '7c9684a6aeae16cff67770b8b57608b1d619b91f76ee4a2c4e5f1071d97dcc93',
 'code/rosr/boot.py': '1caa2b328b3cdd44c641aa42561fcce1a52c987aa7b0fc986b27981a4f661af3',
 'code/rosr/capacity.py': 'c2a6943321e553dd1c534eaacc97d6991bfb6481dba77d0573c2872fcaaea1c9',
 'code/rosr/comparison.py': '3e0b417f95b3c47931b669f1b36bf6828e040ab63b82c4e8361eeb3a84a7e942',
 'code/rosr/continuation.py': '5f5665b9618a5f9a206db5a95a669aa560ecdb721ac6c14ff19fc50c987fffbe',
 'code/rosr/core.py': '0c7810b90d3baff6d9807da628cb17ed4b14ae9d21c0bddc8ce3d1709deec354',
 'code/rosr/criteria.py': '1093cf86371e95aa82cd34ca94c9130e4d1def0d83abfb8f2039f11554db260e',
 'code/rosr/edge.py': '6f233ae6f2cf9912bacdc6892e6698c044c35e236009656c0f8183162aa6b6f2',
 'code/rosr/evaluation.py': 'eecc972312a222ce9ea730dc1b9d5990e3b08d2e702cad59ae81384d5a7b241b',
 'code/rosr/network_audit.py': '84be4c80c152bbc484b776162f40c907089e000e869f47f5215179f0971273bb',
 'code/rosr/network_model.py': '5e964b210dd74c2da17da484bbe37292f55a7cd90781687a404b4da4229a3358',
 'code/rosr/policy.py': 'f1c2a4f26b121885530634437d5a2da19094121f93373c4ff2c443681668e9bd',
 'code/rosr/scheduling.py': 'b035af87fb56d2821f0f04084ace7a49e3ce586cbbca2ed447e00b3581d47774',
 'code/rosr/transmission.py': '35bec20de887269af4fa5f0b76b419de389c97a21f64de89e6e36d633f8ec2f1',
 'code/runtime/audit.py': '492b1ccf02ac179db663c761fa9bfa9dc7b1ca45b8aee9bb262eaad3ea149285',
 'code/runtime/common.py': '241ffa232ccfcccc722a37b527921dd8fe0f50f3f33e016e07b5d1be6270def5',
 'code/runtime/model.py': '4568e58e0f9f3e2db63550ac01c06b562a2b3a951750e3d457a1da1d9aec32ff',
 'code/runtime/routing.py': '23164053f0ce13200b3d8cdf657786e63e9a19f35b94955c0e62ab36a03c7a17',
 'scripts/run_model_bench.py': 'e3eedebd539f75f3e7ace019430c604ee67b7b828bcca97ae34488e29c005469',
 'scripts/run_rosr.py': '8c2e1e68ecacbc8e602dda7753b6d5a6ae794936ed28e16dde467f42c9ada000',
 'scripts/run_rosr_bench.py': '2be12b7a49a274bae347a6f3668a5d1c8057d8dd0957542d2a577ff1cec1d507',
 'scripts/run_scale.py': '4d52072834e6a89250d87b0682aa9eb599d34eca1bf52991ef885d3458dbe2a1',
 'scripts/verify_package.py': 'd5aeafb64151c2cd539f45a308672d1e18ac957e65e39791ca862eb1fdc2f28b',
 'tests/test_architecture.py': 'ef866220b2483fd5ee889bbfebd4376cad953ddec0ac4ebc74ceaf8f930b709c',
 'tests/test_continuation.py': '6f70a4b8800747c4697458d823919173d6ba3ede3ece62c829e20bfd7baebbce',
 'tests/test_energy_optimizations.py': '8f809a04c588bfd69eb0814e7e8bd7f863d9709cfa9ad3884e7e282ac673137c',
 'tests/test_external_controls.py': '0aae1c897127a89cd9636b11ce00253b6f7d2ee7072f3cf089eafcab4a87d45e',
 'tests/test_latest_algorithm.py': '54135f2134fd7b42022fa35fbc6632690145338a5036d9aae4b8515f03646674',
 'tests/test_model_extension.py': 'e91159ddd4d183bc77029519d72728bdc6053320ea04bae5a7887143508d671e',
 'tests/test_review_optimizations.py': '26a70db0ec796b9681ac7e2743500e6dcdf3f6c2755b6ea7aad0575bbd88ad2f',
}
