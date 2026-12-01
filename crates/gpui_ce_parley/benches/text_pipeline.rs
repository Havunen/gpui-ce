use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use gpui::{
    FontFallbacks, PlatformTextSystem, TestTextSystem, TextAlign, TextLayoutOptions,
    TextLayoutRequest, TextRun, font, px,
};
use gpui_ce_parley::ParleyTextSystem;
use gpui_fonts::{
    FontFixture, IBM_PLEX, LILEX, NOTO_ARABIC, NOTO_COLOR_EMOJI, NOTO_HEBREW, NOTO_SANS,
    SOURCE_SERIF,
};
use std::borrow::Cow;

fn text_system(fallbacks: &[FontFixture]) -> (ParleyTextSystem, TextRun) {
    let system = ParleyTextSystem::new(TestTextSystem).with_fallback_families([IBM_PLEX.family]);

    system
        .add_fonts(
            std::iter::once(Cow::Borrowed(IBM_PLEX.data))
                .chain(fallbacks.iter().map(|face| Cow::Borrowed(face.data)))
                .collect(),
        )
        .unwrap();
    let mut descriptor = font(IBM_PLEX.family);
    descriptor.fallbacks = Some(FontFallbacks::from_fonts(
        fallbacks
            .iter()
            .map(|face| face.family.to_owned())
            .collect(),
    ));
    (
        system,
        TextRun {
            len: 0,
            font: descriptor,
            letter_spacing: None,
            ..Default::default()
        },
    )
}

fn code_text() -> String {
    "fn layout(text: &str, width: Pixels) -> LineLayout { cache.get(text, width) } ".repeat(64)
}

fn bench_text_pipeline(criterion: &mut Criterion) {
    let fallbacks = [
        SOURCE_SERIF,
        LILEX,
        NOTO_SANS,
        NOTO_ARABIC,
        NOTO_HEBREW,
        NOTO_COLOR_EMOJI,
    ];
    let (system, base_run) = text_system(&fallbacks[..2]);
    let code = code_text();
    let multilingual =
        "office cafe\u{301} العربية אבג 日本語 ไทย 👩🏽‍💻 🇬🇧 one two three four".repeat(16);

    let mut group = criterion.benchmark_group("parley_text_pipeline");
    group.bench_function("register_borrowed_font", |bencher| {
        bencher.iter_batched_ref(
            || ParleyTextSystem::new(TestTextSystem),
            |system| {
                system
                    .add_fonts(vec![Cow::Borrowed(SOURCE_SERIF.data)])
                    .unwrap()
            },
            BatchSize::PerIteration,
        );
    });

    for (name, text, font_size, wrap_width) in [
        ("layout_code_warm", code.as_str(), 14.0, None),
        (
            "layout_multilingual_warm",
            multilingual.as_str(),
            16.0,
            None,
        ),
        (
            "wrap_multilingual_warm",
            multilingual.as_str(),
            16.0,
            Some(px(480.0)),
        ),
    ] {
        let runs = [TextRun {
            len: text.len(),
            ..base_run.clone()
        }];

        group.bench_function(name, |bencher| {
            bencher.iter(|| {
                system.layout_text(TextLayoutRequest {
                    text,
                    font_size: px(font_size),
                    runs: &runs,
                    options: TextLayoutOptions {
                        wrap_width,
                        text_align: TextAlign::Left,
                        ..Default::default()
                    },
                })
            });
        });
    }

    group.bench_function("layout_multilingual_cold", |bencher| {
        bencher.iter_batched(
            || text_system(&fallbacks[..2]),
            |(system, run)| {
                let runs = [TextRun {
                    len: multilingual.len(),
                    ..run
                }];

                system.layout_text(TextLayoutRequest {
                    text: &multilingual,
                    font_size: px(16.0),
                    runs: &runs,
                    options: TextLayoutOptions {
                        text_align: TextAlign::Left,
                        ..Default::default()
                    },
                })
            },
            BatchSize::SmallInput,
        );
    });

    for count in [2, fallbacks.len()] {
        let (system, mut run) = text_system(&fallbacks[..count]);
        let mut sequence = 0u64;
        group.bench_function(
            format!("layout_short_label_cold_{count}_fallbacks"),
            |bencher| {
                bencher.iter_batched_ref(
                    || {
                        sequence += 1;
                        format!("Author {sequence:016x}")
                    },
                    |label| {
                        run.len = label.len();
                        system.layout_text(TextLayoutRequest {
                            text: label,
                            font_size: px(14.0),
                            runs: std::slice::from_ref(&run),
                            options: TextLayoutOptions::default(),
                        })
                    },
                    BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_text_pipeline);
criterion_main!(benches);
