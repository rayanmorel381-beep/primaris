use crate::{ConvolutionGeometry, TensorLayout};
#[test]
fn dense_strided_permuted_and_eight_dimensional_layouts_share_checked_indexing() {
    let layout = TensorLayout::contiguous([2, 3, 4, 5, 6]).unwrap();
    assert_eq!(layout.strides(), [360, 120, 30, 6, 1]);
    assert_eq!(layout.index([1, 2, 3, 4, 5]), Some(719));
    assert_eq!(layout.span_bytes(4), Some(2880));
    assert_eq!(layout.index([2, 0, 0, 0, 0]), None);
    let view = layout.permuted([0, 2, 3, 4, 1]).unwrap();
    assert_eq!(view.shape(), [2, 4, 5, 6, 3]);
    assert_eq!(view.index([1, 3, 4, 5, 2]), layout.index([1, 2, 3, 4, 5]));
    assert!(!view.is_contiguous());
    assert!(layout.permuted([0, 1, 2, 3, 3]).is_none());
    let padded = TensorLayout::strided([2, 3], [8, 2], 3).unwrap();
    assert_eq!(padded.len(), 6);
    assert_eq!(padded.span_elements(), 16);
    assert_eq!(padded.index([1, 2]), Some(15));
    assert_eq!(
        TensorLayout::contiguous([2; 8]).unwrap().index([1; 8]),
        Some(255)
    );
}
#[test]
fn tensor_layouts_reject_overflow_and_keep_empty_and_scalar_semantics() {
    assert!(TensorLayout::contiguous([usize::MAX, 2]).is_none());
    assert!(TensorLayout::strided([2], [usize::MAX], 1).is_none());
    assert!(TensorLayout::strided([], [], usize::MAX).is_none());
    assert_eq!(TensorLayout::contiguous([]).unwrap().index([]), Some(0));
    let empty = TensorLayout::contiguous([0, usize::MAX, 2]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.span_bytes(4), Some(0));
    assert_eq!(empty.index([0, 0, 0]), None);
    assert!(TensorLayout::contiguous([usize::MAX])
        .unwrap()
        .span_bytes(4)
        .is_none());
}
#[test]
fn convolution_windows_check_stride_dilation_asymmetric_padding_and_overflow() {
    let geometry = ConvolutionGeometry::new(
        [7, 8, 9],
        [3, 2, 3],
        [2, 1, 2],
        [2, 1, 1],
        [1, 0, 2],
        [2, 0, 0],
    )
    .unwrap();
    assert_eq!(geometry.output_shape(), [3, 7, 5]);
    assert_eq!(geometry.input_coordinate([0, 0, 0], [0, 0, 0]), None);
    assert_eq!(
        geometry.input_coordinate([1, 2, 1], [1, 1, 1]),
        Some([3, 3, 1])
    );
    assert_eq!(geometry.input_coordinate([3, 0, 0], [0, 0, 0]), None);
    assert!(ConvolutionGeometry::new([3], [2], [0], [1], [0], [0]).is_none());
    assert!(ConvolutionGeometry::new([3], [2], [1], [0], [0], [0]).is_none());
    assert!(ConvolutionGeometry::new([usize::MAX], [2], [1], [1], [1], [0]).is_none());
    assert!(ConvolutionGeometry::new([2], [3], [1], [1], [0], [0]).is_none());
}

#[test]
fn production_convolution_applies_groups_and_five_spatial_axes_without_allocating() {
    use crate::ConvolutionChannels;
    let geometry = ConvolutionGeometry::new(
        [2, 2, 2, 2, 3],
        [2, 1, 1, 1, 2],
        [1; 5],
        [1; 5],
        [0; 5],
        [0; 5],
    )
    .unwrap();
    let data: [f32; 48] = core::array::from_fn(|i| i as f32 + 1.0);
    let mut output = [0.0f32; 16];
    let channels = ConvolutionChannels {
        batch: 1,
        input: 1,
        output: 1,
        groups: 1,
    };
    assert!(geometry.apply(channels, &data, &[1.0, 2.0, 3.0, 4.0], None, &mut output));
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                for x in 0..2 {
                    let index = ((a * 2 + b) * 2 + c) * 2 + x;
                    let base = a * 12 + b * 6 + c * 3 + x;
                    assert_eq!(output[index], (10 * base + 184) as f32);
                }
            }
        }
    }
    let geometry = ConvolutionGeometry::new([3], [2], [1], [1], [0], [0]).unwrap();
    let channels = ConvolutionChannels {
        batch: 1,
        input: 2,
        output: 2,
        groups: 2,
    };
    let mut output = [0.0f64; 4];
    assert!(geometry.apply(
        channels,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[1.0, 2.0, 3.0, 4.0],
        None,
        &mut output
    ));
    assert_eq!(output, [5.0, 8.0, 32.0, 39.0]);
    output = [77.0; 4];
    assert!(!geometry.apply(
        ConvolutionChannels {
            groups: 0,
            ..channels
        },
        &[],
        &[],
        None,
        &mut output
    ));
    assert_eq!(output, [77.0; 4]);
    assert!(!geometry.apply(
        channels,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[1.0, 2.0, 3.0],
        None,
        &mut output
    ));
    assert!(!geometry.apply(
        channels,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[1.0, 2.0, 3.0, 4.0],
        Some(&[1.0]),
        &mut output
    ));
    assert_eq!(output, [77.0; 4]);
}
