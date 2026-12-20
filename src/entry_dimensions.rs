use crate::{TensorError, TensorProduct};

/// An exact product of positive dimensions, without materializing a tensor.
///
/// The factors need not be prime. A product with no factors is one.
#[derive(Clone, Debug)]
pub struct DimensionProduct {
    factors: Vec<u32>,
}

impl DimensionProduct {
    /// Non-unit cardinalities in index insertion order.
    ///
    /// For an ambient entry count, each index is repeated once per site
    /// in its support. Leaves the exact product available on overflow.
    pub fn factors(&self) -> &[u32] {
        &self.factors
    }

    /// Converts the product to an integer, or returns `None` if it exceeds
    /// `u128::MAX`.
    pub fn checked_value(&self) -> Option<u128> {
        self.factors
            .iter()
            .try_fold(1u128, |value, &factor| value.checked_mul(factor.into()))
    }

    /// Estimates the base-two logarithm without forming the product.
    ///
    /// Available even when [Self::checked_value] overflows.
    pub fn log2(&self) -> f64 {
        self.factors
            .iter()
            .map(|&factor| f64::from(factor).log2())
            .sum()
    }
}

impl TensorProduct {
    /// Returns the dimension at one site, or [TensorError::UnknownSite]
    /// if the site ID is outside this product.
    ///
    /// The local basis records one independent label per incident index, so
    /// the dimension is the product of those cardinalities. An isolated site
    /// has dimension one. Coincident points still have separate site IDs.
    pub fn local_dimension(&self, site: usize) -> Result<DimensionProduct, TensorError> {
        if site >= self.site_count() {
            return Err(TensorError::UnknownSite(site));
        }
        let factors = self
            .supports()
            .filter_map(|(sites, values)| (values > 1 && sites.contains(&site)).then_some(values))
            .collect();
        Ok(DimensionProduct { factors })
    }

    /// Returns the local dimensions in site ID order.
    ///
    /// Computes all dimensions in one pass over the index supports. A
    /// product with no sites has no local dimensions.
    pub fn local_dimensions(&self) -> Vec<DimensionProduct> {
        let mut dimensions = vec![
            DimensionProduct {
                factors: Vec::new()
            };
            self.site_count()
        ];
        for (sites, values) in self.supports().filter(|&(_, values)| values > 1) {
            for &site in sites {
                dimensions[site].factors.push(values);
            }
        }
        dimensions
    }

    /// Counts all scalar entries in the ambient tensor format, including zeros.
    ///
    /// This is the product of the local dimensions, or equivalently the
    /// product of each index cardinality raised to the size of its support.
    /// The empty product is a scalar with one entry. This is not a rank or
    /// a count of nonzero entries.
    ///
    /// # Examples
    ///
    /// ```
    /// use adelica::{Point, TensorProduct};
    ///
    /// let points = [(0., 0.), (1., 0.), (2., 0.)]
    ///     .map(|(x, y)| Point::new(x, y).unwrap());
    /// let mut tensor = TensorProduct::new(points);
    /// tensor.add_index(&[0, 1], 2).unwrap();
    /// tensor.add_index(&[1, 2], 3).unwrap();
    ///
    /// assert_eq!(tensor.local_dimension(1).unwrap().checked_value(), Some(6));
    /// // The format is 2 × 6 × 3, even though only 6 entries are nonzero.
    /// assert_eq!(tensor.ambient_entry_count().checked_value(), Some(36));
    /// ```
    pub fn ambient_entry_count(&self) -> DimensionProduct {
        let factors = self
            .supports()
            .filter(|&(_, values)| values > 1)
            .flat_map(|(sites, values)| std::iter::repeat_n(values, sites.len()))
            .collect();
        DimensionProduct { factors }
    }
}
